"""Write the training data of the backpacks: train.jsonl, valid.jsonl and stats.json.

    python v3/backpacks/make_train.py

Each command goes through the engines, with the instructions that CGRM-Lab gives. Python has solved the same question before,
from its data and without the engine, and both have to agree. If one differs, nothing is written.

A row has the conversation and `learn`, the places of the messages that the model has to learn to write. A wrong command that
is there to be corrected isn't one of them.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict

import logic_topics
import no_topics
import other_topics
from grade import grade, worth_telling
from lab import HERE, LATER, compact, packs_for, ran, run, tagged

sys.path.append(str(HERE.parent))
import chat  # noqa: E402
from logic_topics import pick  # noqa: E402
from check_overlap import LIMIT, SHARED  # noqa: E402
from common import exact, likeness, read_jsonl, shingles, wording, write_jsonl  # noqa: E402

SEED = 2028
VALID = 0.05
OPENINGS = {"en": ["", "", "", "", "", "", "Quick one: ", "Can you help me? ", "Hi. "], "es": ["", "", "", "", "", "", "Una rápida: ", "¿Me ayudas? ", "Hola. "]}


# --- wrong commands to correct ----------------------------------------------------------------------------------------------

def unreadable(rng: random.Random, commands: list[dict]) -> str | None:
    """The commands with a slip that Lab can't mend, so nothing is run."""
    text = tagged(commands)
    options = [re.sub(r'"diameter":(\d+)', r'"diameter":2*\1/2', text, count=1), re.sub(r'"height":(\d+)', r'"height":h=\1', text, count=1), text.replace('","', "','", 1), text.replace('":"', '":', 1),
               "<cgrm>" + re.sub(r"[\[\]{}\"]", "", compact(commands))[:120] + "</cgrm>"]
    options = [t for t in options if t != text]
    return rng.choice(options) if options else None


def spoiled(rng: random.Random, command: dict) -> dict | None:
    """The command with a mistake that the engine refuses, of the kind that models make."""
    c = copy.deepcopy(command)
    op = c["op"]

    def rename(a: str, b: str) -> dict:
        return {b if k == a else k: v for k, v in c.items()}
    if op == "entails":
        return rng.choice([lambda: rename("conclusion", "goal"), lambda: rename("premises", "assumptions"), lambda: {**c, "conclusion": c["conclusion"] + " &&"}, lambda: {"op": op, "formula": f"({' && '.join(c['premises'])}) -> {c['conclusion']}"}])()
    if op in ("sat", "tautology"):
        return rng.choice([lambda: rename("formula", "expression"), lambda: {**c, "formula": c["formula"] + ")"}])()
    if op == "equivalent":
        return rng.choice([lambda: {"op": op, "formulas": [c["lhs"], c["rhs"]]}, lambda: {**{k: v for k, v in c.items() if k not in ("lhs", "rhs")}, "a": c["lhs"], "b": c["rhs"]}])()
    if op == "csp":
        name = next(iter(c["variables"]))
        return rng.choice([lambda: rename("constraints", "rules"), lambda: {**c, "constraints": [*c["constraints"], f"{name} != Other"]}, lambda: {**c, "domains": c["variables"], "variables": list(c["variables"])}])()
    if op == "deduce":
        return rng.choice([lambda: rename("query", "goal"), lambda: {k: v for k, v in c.items() if k != "query"}, lambda: {**c, "rules": [r.replace(":-", "<-") for r in c["rules"]]}])()
    if op == "graph" and "start" in c:
        return rng.choice([lambda: {k: v for k, v in c.items() if k != "end"}, lambda: rename("start", "from"), lambda: rename("edges", "links")])()
    if op == "hoare":
        return rng.choice([lambda: rename("program", "code"), lambda: {k: v for k, v in c.items() if k != "ensures"}, lambda: {**c, "program": c["program"].replace("return ", "return = ", 1)}])()
    if op == "audio":
        track = c["tracks"][0] if "tracks" in c else c
        if "math_code" in c:
            hertz = re.search(r"tau\*(\d+)\*t", c["math_code"])[1]
            return rng.choice([lambda: {**c, "math_code": c["math_code"].replace(f"tau*{hertz}*t", "tau*f*t")}, lambda: {**c, "math_code": c["math_code"].replace("sin(tau*", "sen(tau*", 1)},
                               lambda: {**c, "math_code": c["math_code"].replace(f"{hertz}*t)", f"{hertz}*t", 1)}])()
        name = rng.choice({"karplus": ["guitar", "pluck", "string"], "fm": ["piano", "bell"], "subtractive": ["bass", "synth", "strings"], "percussion": ["drums", "drum"]}[track["engine"]])
        rng.choice([lambda: track.update(engine=name), lambda: track.update(pattern=re.sub(r":(\d)", r"/\1", track["pattern"])), lambda: track.update(pattern=track["pattern"].replace(":", ":x", 1))])()
        return c
    if op == "solid":
        text = json.dumps(c)
        options = [t for t in (text.replace('"op": "box"', '"op": "cube"', 1), text.replace('"op": "sphere"', '"op": "ball"', 1), text.replace('"height":', '"length":', 1), text.replace('"subtract"', '"difference"', 1), text.replace('"op": "cylinder"', '"op": "rod"', 1),
                               text.replace('"steel_304"', '"iron"').replace('"brass"', '"bronze"').replace('"oak_wood"', '"pine"').replace('"pla"', '"plastic"')) if t != text]
        return json.loads(rng.choice(options)) if options else None
    return None


# --- questions ------------------------------------------------------------------------------------------------------------------

def article(text: str) -> str:
    return re.sub(r"\ba (?=(?:oak|aluminum|ABS|orange)\b)", "an ", text)


def draw(rng: random.Random, test: list[str]) -> list[dict]:
    items = []
    taken, near = {exact(q) for q in test}, [shingles(q) for q in test]
    for name, (make, count) in {**logic_topics.FAMILIES, **other_topics.FAMILIES}.items():
        seen = Counter()
        done = tries = 0
        while done < count:
            tries += 1
            if tries > 60 * count:
                raise SystemExit(f"{name}: only {done} different questions")
            lang = "en" if done % 2 == 0 else "es"
            item = make(rng, lang)
            if not item:
                continue
            item["question"] = rng.choice(OPENINGS[lang]) + article(item["question"])
            # A picture makes the question another one.
            key = exact(item["question"]) + json.dumps(item.get("picture", ""))
            mine = shingles(item["question"])
            if any(len(mine & other) >= SHARED and likeness(mine, other) > LIMIT for other in near):
                continue
            if key in taken or seen[item["answer"].get("verdict")] > 0.62 * count and name not in ("undecided", "narrowed"):
                continue
            taken.add(key)
            seen[item["answer"].get("verdict")] += "verdict" in item["answer"]
            item |= {"group": name, "lang": lang}
            if rng.random() < 0.16 and "tries" not in item and item["commands"] and (wrong := spoiled(rng, item["commands"][-1])):
                item["before"] = [wrong]
            elif rng.random() < 0.04 and "tries" not in item and item["commands"] and (text := unreadable(rng, item["commands"])):
                item["before"] = text
            if rng.random() < 0.18:
                item["packs"] = "all"
            items.append(item)
            done += 1
    return items


def without_commands(rng: random.Random) -> list[dict]:
    out = []
    for lang, pairs in (("en", chat.EN + no_topics.EN), ("es", chat.ES + no_topics.ES)):
        for question, reply in pairs:
            out.append({"group": "nothing to check", "lang": lang, "question": question, "commands": [], "answer": {"none": True}, "packs": "all", "reply": reply})
    return out


def calculations(rng: random.Random) -> list[dict]:
    """The questions of the version 3 data, now with Lab's instructions and results."""
    out = []
    for r in read_jsonl(HERE.parent / "train.jsonl"):
        if r["group"] == "plot":
            continue
        item = {"lang": r["lang"], "question": r["messages"][1]["content"], "reply": r["messages"][-1]["content"], **({"packs": "all"} if rng.random() < 0.3 else {})}
        if len(r["messages"]) == 3:
            out.append({**item, "group": "nothing to check", "commands": [], "answer": {"none": True}})
            continue
        commands = json.loads(r["messages"][2]["content"][6:-7])
        old = json.loads(re.search(r"<res>(.*)</res>", r["messages"][3]["content"], re.S)[1])
        # A refusal is the answer: there is nothing to correct in 5/0, and the model says why there is no number.
        codes = [r["code"] for r in old if not r["ok"]]
        refused = {"refused": codes} if codes else {}
        out.append({**item, "group": "no answer exists" if refused else "calculation", "commands": commands, "answer": {"pack": "sci"}, "old": old, **refused})
    return out


def plots(rng: random.Random) -> list[dict]:
    """The plots of the version 3 data."""
    out = []
    for r in read_jsonl(HERE.parent / "train.jsonl"):
        if r["group"] != "plot":
            continue
        commands = json.loads(r["messages"][2]["content"][6:-7])
        title = re.search(r'title\("([^"]*)"\)', commands[-1]["code"])[1]
        say = pick(rng, f'Here is the plot, "{title}". You can see it above.', f'The plot is ready: "{title}".') if r["lang"] == "en" else pick(rng, f"Aquí tienes la gráfica, «{title}».", f"La gráfica está lista: «{title}».")
        out.append({"group": "plot", "lang": r["lang"], "question": r["messages"][1]["content"], "commands": commands, "answer": {"pack": "canvas", "also": ["sci"]}, "reply": say})
    return out


# --- rows ---------------------------------------------------------------------------------------------------------------------------

def alike(old: object, new: object) -> bool:
    """The same numbers and units. Notes and times can differ."""
    if isinstance(old, dict):
        return isinstance(new, dict) and all(alike(v, new.get(k)) for k, v in old.items() if k == "unit" or not isinstance(v, str))
    if isinstance(old, list):
        return isinstance(new, list) and len(old) == len(new) and all(map(alike, old, new))
    if isinstance(old, float) or isinstance(new, float):
        return isinstance(new, (int, float)) and math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-300)
    return old == new


def wrong_answer(item: dict, answer: dict, results: list[dict]) -> str | None:
    """Why the engines don't agree with Python, if they don't."""
    if item["group"] == "pictures":
        read = answer["rounds"][0]["results"][0]
        found = sorted((f["shape"], other_topics.tint(f["color"], True)) for f in read["shapes"])
        same = found == sorted(item["shapes"]) and other_topics.tint(read["background"], True) == other_topics.tint(item["picture"]["ground"], True)
        return None if same else f"drawn {item['shapes']}, found {found}"
    if not item["commands"]:
        return None
    if "refused" in item:
        return None if [r.get("code") for r in results if not r["ok"]] == item["refused"] else "another refusal than in the version 3 data"
    if refused := next((r for r in results if not r["ok"]), None):
        return f"refused: {refused.get('error')}"
    if item["group"] == "calculation":
        # The proxy and Lab have the same engine in two languages, so the last digit can differ.
        return None if len(results) == len(item["old"]) and all(map(alike, item["old"], results)) else "another value than in the version 3 data"
    if item["group"] == "plot":
        return None if results[-1]["kind"] == "figure" else "no plot"
    got = grade({"answer": item["answer"]}, answer)
    if got == "right" and "length" in item and item["length"] is not None and float(results[-1]["length"]) != item["length"]:
        return f"the route is {item['length']} long in Python"
    if got == "right" and item["answer"].get("verdict", results[-1].get("verdict")) != results[-1].get("verdict"):
        return f"{item['answer']['verdict']} in Python, {results[-1]['verdict']} in the engine"
    return None if got == "right" else got


def row(item: dict, answer: dict, results: list[dict]) -> dict:
    """The turn as Lab held it. A mistake that is there to be corrected isn't learned; a good command that the engine can't take whole is."""
    messages = answer["messages"]
    assert messages[-1]["content"] == LATER
    reply = item["reply"] if "reply" in item else item["say"](results or answer["rounds"][0]["results"])
    messages[-1] = {"role": "assistant", "content": reply}
    wrong = tagged(item["before"]) if isinstance(item.get("before"), list) else None
    learn = [k for k, m in enumerate(messages) if m["role"] == "assistant" and m["content"] != wrong]
    return {"group": item["group"], "lang": item["lang"], "learn": learn, "messages": messages}


def main() -> None:
    rng = random.Random(SEED)
    examples: dict[str, str] = {}
    items = draw(rng, [r["question"] for r in read_jsonl(HERE / "test.jsonl")]) + without_commands(rng) + calculations(rng) + plots(rng)
    packs = [p for p, _ in packs_for(items)]
    first = [i.get("tries") or ([i["before"]] if "before" in i else []) for i in items]
    answers = run(items, packs, [[*f, *([i["commands"]] if i["commands"] else [])] for f, i in zip(first, items)])
    rows, bad, dropped, extra = [], [], Counter(), Counter()
    for before, item, answer in zip(first, items, answers):
        turns = [t for t in answer["rounds"] if t["round"]]
        if "before" in item and all(r["ok"] or r["code"] == "REPLACED" for r in turns[0]["results"]):
            # The engine takes this mistake, so there is nothing to correct.
            dropped[f"mistakes that Lab or the engine takes: {item['group']}"] += 1
            continue
        results = turns[len(before)]["results"] if item["commands"] else []
        if any(worth_telling(r) for r in results) and not item.get("warns"):
            dropped["engine warnings, for example thin walls"] += 1
            examples.setdefault(next(worth_telling(r) for r in results if worth_telling(r))[0][:150], item["question"])
            continue
        if item["group"] == "plot" and "[Data plots and curves" not in answer["messages"][0]["content"]:
            dropped["plots whose question doesn't bring Lab's guide for plots"] += 1
            continue
        if fault := wrong_answer(item, answer, results):
            bad.append(f"{item['group']}: {item['question']}\n    {fault}\n    {compact(item['commands'])[:400]}\n    {compact(results[-1])[:400] if results else ''}")
            continue
        extra["Lab doubts the right commands"] += any("doubts" in line for line in answer["log"])
        extra["Lab asks for something that isn't needed"] += any("asks the model for it" in line for line in answer["log"])
        rows.append(row(item, answer, results))
    print(f"{len(items)} questions, {len(rows)} rows. Left out: {dict(dropped)}. {dict(extra)}")
    for text, question in examples.items():
        print(f"  {text}\n      {question}")
    if bad:
        print("\n".join(bad[:40]))
        raise SystemExit(f"{len(bad)} answers differ. Nothing was written.")
    # A whole wording goes to one side, so the validation says something about new questions.
    groups = defaultdict(list)
    for r in rows:
        groups[wording(r["messages"][1]["content"])].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    valid: list[dict] = []
    while len(valid) < VALID * len(rows):
        valid += groups.pop(keys.pop())
    train = [r for g in groups.values() for r in g]
    rng.shuffle(train)
    rng.shuffle(valid)
    write_jsonl(HERE / "train.jsonl", train)
    write_jsonl(HERE / "valid.jsonl", valid)
    sizes = sorted(sum(len(m["content"]) for m in r["messages"]) for r in rows)
    stats = {"seed": SEED, **{name: {"examples": len(some), "languages": dict(sorted(Counter(r["lang"] for r in some).items())), "groups": dict(sorted(Counter(r["group"] for r in some).items()))} for name, some in (("train", train), ("valid", valid))},
             "with an error that is corrected": sum(any("returned ok=false" in m["content"] or "could not be read" in m["content"] for m in r["messages"]) for r in rows if r["group"] != "no answer exists"), "longest, in characters": sizes[-1], "half are under, in characters": sizes[len(sizes) // 2]}
    (HERE / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
