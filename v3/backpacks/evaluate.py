"""Ask a model the questions of the backpacks' test through CGRM-Lab's own code, and count what it gets right.

    python v3/backpacks/evaluate.py --url http://localhost:1337/v1 --model NAME

The runner holds the turn as Lab does: its instructions, the engines, and its corrections and reminders, in up to three rounds.
The model gets the backpacks that Lab chooses, plus the one that the question needs if Lab misses it.

Lab doesn't turn off the reasoning of a model that has it: that is an option of the server. With llama.cpp it is
--reasoning-budget 0 --chat-template-kwargs '{"enable_thinking":false}'.

--calculations asks the questions of ../test.jsonl instead, which are only about numbers, and grades them as v3/evaluate.mjs does. It needs Node 22
and a clone of CGRM, given with --cgrm-repo.

Other options: --every 8 asks one question of each 8 (--first 1 starts at the second), --parallel 4 asks several at a time, --out FILE says where to save the
replies, --again grades the saved ones without asking. A key goes in CGRM_BENCH_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grade import VERDICTS, grade, grade_words
from lab import HERE, LATER, ask, packs_for, ran, request, try_programs

GROUPS = {"arguments": "Does it follow?", "liars": "Who is lying", "formulas": "Always true, or the same", "puzzles": "Puzzles with conditions",
          "rules": "Facts and rules", "routes": "Routes and orders", "theories": "Axioms and theorems", "programs": "Small programs", "sound": "Sound",
          "solids": "3D pieces", "drawings": "Drawings", "plots": "Plots of data and curves", "pictures": "Attached pictures", "choosing": "Choosing, every card in view",
          "corrections": "Correcting a command", "explaining": "Saying what came out"}


# What v3/grade.mjs adds to the names above.
OF_NUMBERS = {"unit": "right number without its unit", "error": "right number, wrong or missing uncertainty", "number": "another number",
              "accepted": "gave a number where there is none", "plot": "another plot, or none"}


def only_numbers(item: dict, answer: dict) -> dict:
    """The calculation that stands at the end of a turn: the last round that has one, as in v3/evaluate.mjs."""
    rounds = [list(zip(t["commands"], t["results"])) for t in answer["rounds"] if t["round"]]
    done = [pair for r in rounds for pair in r]
    if item["answer"].get("none"):
        return {"commands": [c for c, _ in done]}
    if "plot" in item["answer"]:
        drawn = [c for c, _ in done if c.get("op") == "figure"]
        return {"commands": [c for c, r in done if c.get("op") in ("assert", "eval") and r["ok"]] + drawn[-1:]}
    last = next((r for r in ([p for p in r if p[0].get("op") in ("assert", "eval")] for r in reversed(rounds)) if r), [])
    evals = [r for c, r in last if c["op"] == "eval"]
    results = [r for _, r in last]
    final = (evals or results or [None])[-1]
    result = final if not final or final["ok"] else next(r for r in results if not r["ok"])
    return {"commands": [c for c, _ in last], "result": result, "unreadable": not last and any(t["round"] and not t["commands"] for t in answer["rounds"])}


def needs(item: dict) -> dict:
    """The question with the backpack that it needs, which the calculations don't say."""
    return item if "pack" in item["answer"] or item["answer"].get("none") else {**item, "answer": {"pack": "canvas", "also": ["sci"]} if "plot" in item["answer"] else {"pack": "sci"}}


def grade_numbers(repo: str, answers: list[dict]) -> list[str]:
    script = ["node", str(HERE / "grade_calculations.mjs"), "--cgrm-repo", repo]
    done = subprocess.run(script, input="\n".join(map(json.dumps, answers)), capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(done.stderr)
    return done.stdout.split()


def talk(args: argparse.Namespace, item: dict, packs, saved: dict | None) -> dict:
    """The turn of a question, with the model or with the replies that it gave before."""
    given = item.get("before") or (item["commands"] if "says" in item["answer"] and item["commands"] else None)
    if saved:
        *script, last = saved["said"]
        # A question whose turn has only the answer has no script.
        ask_for = request(item, packs, script, last)
    else:
        # The explanation is only asked for where it is what counts.
        last = None if "says" in item["answer"] else LATER
        ask_for = request(item, packs, [given] if given else [], last) | {"url": args.url, "model": args.model}
    answer = ask([ask_for])[0]
    if "failed" in answer:
        return {"verdict": "failed", "error": answer["failed"][:300]}
    if args.calculations:
        verdict = grade_numbers(args.cgrm_repo, [{"answer": item["answer"], **only_numbers(item, answer)}])[0]
        return {"verdict": verdict, "said": answer["said"], "log": answer["log"], "results": [t["results"] for t in answer["rounds"] if t["round"]]}
    try_programs([item], [answer])
    verdict = grade_words(item, answer["messages"][-1]["content"]) if "says" in item["answer"] else grade(item, answer)
    return {"verdict": verdict, "said": answer["said"], "log": answer["log"], "results": [t["results"] for t in answer["rounds"] if t["round"]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:1337/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--calculations", action="store_true")
    ap.add_argument("--cgrm-repo", default="../CGRM")
    args = ap.parse_args()
    out = args.out or HERE / "results" / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', args.model)}{'-calculations' * args.calculations}.jsonl"
    test = HERE.parent / "test.jsonl" if args.calculations else HERE / "test.jsonl"
    items = [json.loads(line) for line in test.read_text(encoding="utf-8").splitlines()][args.first::args.every]
    saved = {e["id"]: e for e in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if args.again else {}
    if args.again:
        items = [i for i in items if "said" in saved.get(i["id"], {})]
    routed = packs_for([needs(i) for i in items])
    done = 0

    def one(k: int) -> dict:
        nonlocal done
        item, (packs, chosen) = items[k], routed[k]
        entry = {"id": item["id"], "group": item["group"], "lang": item["lang"]}
        entry |= talk(args, item, packs, saved.get(item["id"]))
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
    for group, name in ({i["group"]: i["group"].capitalize() for i in items} if args.calculations else GROUPS).items():
        share(name, [e for e in asked if e["group"] == group])
    print()
    share("In English", [e for e in asked if e["lang"] == "en"])
    share("In Spanish", [e for e in asked if e["lang"] == "es"])
    share("All", asked)
    print()
    for name, count in Counter(e["verdict"] for e in asked if e["verdict"] != "right").most_common():
        print(f"{count:3}  {(VERDICTS | OF_NUMBERS)[name]}")
    if len(asked) < len(entries):
        print(f"{len(entries) - len(asked):3}  not asked: {next(e['error'] for e in entries if e['verdict'] == 'failed')}")
    print(f"\nEvery reply is in {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
