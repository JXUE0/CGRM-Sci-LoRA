"""Ask a model the questions of the backpacks' test, in the same way as CGRM-Lab, and count what it gets right.

    python v3/backpacks/evaluate.py --url http://localhost:1337/v1 --model NAME

The model gets Lab's instructions with the backpacks that Lab chooses, plus the one that the question needs if Lab misses it.
It writes commands, the engines run them, and after an error it has up to three rounds to correct them.

Other options: --every 8 asks one question of each 8, --parallel 4 asks several at a time, --no-think turns off the reasoning
of models that have it, --out FILE says where to save the replies, --again grades the saved ones without asking. A key goes in
CGRM_BENCH_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grade import VERDICTS, grade, grade_words
from lab import HERE, NOTHING, ROUNDS, Unreadable, after, ask, first_block, packs_for, read_commands, request, run, tagged

GROUPS = {"arguments": "Does it follow?", "liars": "Who is lying", "formulas": "Always true, or the same", "puzzles": "Puzzles with conditions",
          "rules": "Facts and rules", "routes": "Routes and orders", "theories": "Axioms and theorems", "programs": "Small programs", "sound": "Sound",
          "solids": "3D pieces", "drawings": "Drawings", "pictures": "Attached pictures", "choosing": "Choosing, every card in view",
          "corrections": "Correcting a command", "explaining": "Saying what came out"}


def chat(args: argparse.Namespace, messages: list[dict], most: int = 900) -> str:
    body = {"model": args.model, "messages": messages, "max_tokens": most, "temperature": 0}
    if args.no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("CGRM_BENCH_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    call = urllib.request.Request(f"{args.url.rstrip('/')}/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(call, timeout=1800) as reply:
        text = json.load(reply)["choices"][0]["message"].get("content") or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def talk(args: argparse.Namespace, item: dict, packs) -> dict:
    """The rounds of Lab. Gives the replies and the commands of each round; a None says that they couldn't be read."""
    system = ask([request(item, packs)])[0]["system"]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": item["question"]}]
    rounds: list = []
    replies: list[str] = []

    def results() -> list[dict]:
        return ask([request(item, packs, rounds)])[0]["results"][-1]

    given = item.get("before") or (item["commands"] if "says" in item["answer"] else None)
    if given:
        rounds.append(given)
        messages += [{"role": "assistant", "content": tagged(given)}, {"role": "user", "content": after(results())}]
    if "says" in item["answer"]:
        return {"replies": [chat(args, messages)], "rounds": rounds}
    first = len(rounds) + 1
    for number in range(first, ROUNDS + 1):
        text = first_block(chat(args, messages))
        replies.append(text)
        try:
            commands = read_commands(text)
        except Unreadable:
            return {"replies": replies, "rounds": [*rounds, None]}
        if not commands:
            return {"replies": replies, "rounds": rounds if number > first else [*rounds, []]}
        if not all(isinstance(c, dict) for c in commands):
            return {"replies": replies, "rounds": [*rounds, None]}
        rounds.append(commands)
        got = results()
        if all(r["ok"] for r in got):
            break
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": after(got, number)}]
    return {"replies": replies, "rounds": rounds}


def verdict(item: dict, entry: dict, packs) -> str:
    if "says" in item["answer"]:
        return grade_words(item, entry["replies"][-1])
    last = entry["rounds"][-1]
    if not last:
        return grade(item, last, None)
    return grade(item, last, run([item], [packs], [entry["rounds"]])[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:1337/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--again", action="store_true")
    args = ap.parse_args()
    out = args.out or HERE / "results" / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', args.model)}.jsonl"
    items = [json.loads(line) for line in (HERE / "test.jsonl").read_text(encoding="utf-8").splitlines()][::args.every]
    saved = {e["id"]: e for e in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if args.again else {}
    if args.again:
        items = [i for i in items if i["id"] in saved]
    routed = packs_for(items)
    done = 0

    def one(k: int) -> dict:
        nonlocal done
        item, (packs, chosen) = items[k], routed[k]
        entry = {"id": item["id"], "group": item["group"], "lang": item["lang"]}
        try:
            entry |= {key: saved[item["id"]][key] for key in ("replies", "rounds")} if args.again else talk(args, item, packs)
            entry["verdict"] = verdict(item, entry, packs)
        except (urllib.error.URLError, TimeoutError, KeyError, ConnectionError) as error:
            entry |= {"verdict": "failed", "error": f"{type(error).__name__}: {error}"[:300]}
        done += 1
        print(f"\r{done} of {len(items)}", end="", file=sys.stderr, flush=True)
        return entry

    with ThreadPoolExecutor(args.parallel) as pool:
        entries = list(pool.map(one, range(len(items))))
    print(file=sys.stderr)
    asked = [e for e in entries if e["verdict"] != "failed"]
    if not asked:
        raise SystemExit(f"No question could be asked. {entries[0]['error']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)

    def share(name: str, some: list[dict]) -> None:
        right = sum(e["verdict"] == "right" for e in some)
        if some:
            print(f"{name:32}{right:3} of {len(some):3}  {100 * right / len(some):3.0f}%")
    print(f"{args.model}\n")
    for group, name in GROUPS.items():
        share(name, [e for e in asked if e["group"] == group])
    print()
    share("In English", [e for e in asked if e["lang"] == "en"])
    share("In Spanish", [e for e in asked if e["lang"] == "es"])
    share("All", asked)
    print()
    for name, count in Counter(e["verdict"] for e in asked if e["verdict"] != "right").most_common():
        print(f"{count:3}  {VERDICTS[name]}")
    if len(asked) < len(entries):
        print(f"{len(entries) - len(asked):3}  not asked: {next(e['error'] for e in entries if e['verdict'] == 'failed')}")
    print(f"\nEvery reply is in {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
