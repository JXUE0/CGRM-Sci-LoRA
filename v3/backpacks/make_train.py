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
from grade import grade
from lab import HERE, NOTHING, after, compact, packs_for, run, tagged

sys.path.append(str(HERE.parent))
import chat  # noqa: E402
from common import exact, read_jsonl, wording, write_jsonl  # noqa: E402

SEED = 2028
VALID = 0.05
OPENINGS = {"en": ["", "", "", "", "", "", "Quick one: ", "Can you help me? ", "Hi. "], "es": ["", "", "", "", "", "", "Una rápida: ", "¿Me ayudas? ", "Hola. "]}
CALCULATIONS = 420


# --- wrong commands to correct ----------------------------------------------------------------------------------------------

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
        track = c["tracks"][0]
        if "math_code" in track:
            code = track.pop("math_code")
            return rng.choice([lambda: {**c, "tracks": [{"synth": {"engine": "math", "math_code": code}}]}, lambda: {k: v for k, v in {**c, "tracks": [{**track, "math_code": code}]}.items() if k != "duration_s"}])()
        name = rng.choice({"karplus": ["guitar", "pluck", "string"], "fm": ["piano", "bell"], "subtractive": ["saw", "bass", "synth"], "percussion": ["drums", "drum"]}[track["synth"]["engine"]])
        track["synth"]["engine"] = name
        return c
    if op == "model3d":
        text = json.dumps(c)
        options = [t for t in (text.replace('"radius":', '"diameter":', 1), text.replace('"height":', '"length":', 1), text.replace('"subtract"', '"difference"', 1),
                               text.replace('"steel_304"', '"steel"').replace('"aluminum_6061"', '"aluminum"').replace('"oak_wood"', '"oak"').replace('"titanium_ti64"', '"titanium"')) if t != text]
        return json.loads(rng.choice(options)) if options else None
    return None


# --- questions ------------------------------------------------------------------------------------------------------------------

def article(text: str) -> str:
    return re.sub(r"\ba (?=(?:oak|aluminum|ABS|orange)\b)", "an ", text)


def draw(rng: random.Random, taken: set[str]) -> list[dict]:
    items = []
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
            if key in taken or seen[item["answer"].get("verdict")] > 0.62 * count and name not in ("undecided", "narrowed"):
                continue
            taken.add(key)
            seen[item["answer"].get("verdict")] += "verdict" in item["answer"]
            item |= {"group": name, "lang": lang}
            if rng.random() < 0.16 and "tries" not in item and (wrong := spoiled(rng, item["commands"][-1])):
                item["before"] = [wrong]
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
    """Questions of the version 3 data, now with Lab's instructions and results."""
    rows = [r for r in read_jsonl(HERE.parent / "train.jsonl") if r["group"] not in ("no calculation", "plot") and len(r["messages"]) == 5 and "ok\":false" not in r["messages"][3]["content"]]
    out = []
    for r in rng.sample(rows, CALCULATIONS):
        _, user, command, result, reply = r["messages"]
        commands = json.loads(command["content"][6:-7])
        old = json.loads(re.search(r"<res>(.*)</res>", result["content"], re.S)[1])
        out.append({"group": "calculation", "lang": r["lang"], "question": user["content"], "commands": commands, "answer": {"pack": "sci"}, "reply": reply["content"], "old": old, **({"packs": "all"} if rng.random() < 0.3 else {})})
    return out


# --- rows ---------------------------------------------------------------------------------------------------------------------------

def wrong_answer(item: dict, answer: dict) -> str | None:
    """Why the engines don't agree with Python, if they don't."""
    results = answer["results"][-1]
    if not item["commands"]:
        return None
    if refused := next((r for r in results if not r["ok"]), None):
        return f"refused: {refused.get('error')}"
    if item["group"] == "calculation":
        # The proxy and Lab have the same engine in two languages, so the last digit can differ.
        same = all(a.get("unit") == b.get("unit") and math.isclose(a.get("value") or 0, b.get("value") or 0, rel_tol=1e-9) for a, b in zip(results, item["old"]))
        return None if same else "another value than in the version 3 data"
    if item["group"] == "pictures":
        found = sorted((f["shape"], other_topics.tint(f["color"], True)) for f in results[-1]["shapes"])
        same = found == sorted(item["shapes"]) and other_topics.tint(results[-1]["background"], True) == other_topics.tint(item["picture"]["ground"], True)
        return None if same else f"drawn {item['shapes']}, found {found}"
    got = grade({"answer": item["answer"]}, item["commands"], answer)
    if got == "right" and "length" in item and item["length"] is not None and float(results[-1]["length"]) != item["length"]:
        return f"the route is {item['length']} long in Python"
    if got == "right" and item["answer"].get("verdict", results[-1].get("verdict")) != results[-1].get("verdict"):
        return f"{item['answer']['verdict']} in Python, {results[-1]['verdict']} in the engine"
    return None if got == "right" else got


def same_each_time(result: dict) -> dict:
    """The times that the engines took change on each run. Fixed here, the data come out the same."""
    return {k: {"latency_ms": 0.002, "render_ms": 8.0}.get(k, v) for k, v in result.items()}


def row(item: dict, answer: dict) -> dict:
    messages = [{"role": "system", "content": answer["system"]}, {"role": "user", "content": item["question"]}]
    learn = []

    def write(text: str, learned: bool = True) -> None:
        if learned:
            learn.append(len(messages))
        messages.append({"role": "assistant", "content": text})

    results = [[same_each_time(r) for r in round_] for round_ in answer["results"]]
    if not item["commands"]:
        write("<cgrm>[]</cgrm>")
        messages.append({"role": "user", "content": NOTHING})
        write(item["reply"])
        return {"group": item["group"], "lang": item["lang"], "learn": learn, "messages": messages}
    if len(results) > 1:
        # A mistake is shown to be corrected. A question that the engine can't take whole is a good command.
        write(tagged(item["before"] if "before" in item else item["tries"][0]), learned="tries" in item)
        messages.append({"role": "user", "content": after(results[0], 1)})
    write(tagged(item["commands"]))
    messages.append({"role": "user", "content": after(results[-1], len(results))})
    write(item["reply"] if "reply" in item else item["say"](results[-1]))
    return {"group": item["group"], "lang": item["lang"], "learn": learn, "messages": messages}


def main() -> None:
    rng = random.Random(SEED)
    taken = {exact(r["question"]) for r in read_jsonl(HERE / "test.jsonl")}
    items = draw(rng, taken) + without_commands(rng) + calculations(rng)
    packs = [p for p, _ in packs_for(items)]
    first = [i.get("tries") or ([i["before"]] if "before" in i else []) for i in items]
    answers = run(items, packs, [[*f, i["commands"]] for f, i in zip(first, items)])
    rows, bad, dropped = [], [], Counter()
    for item, answer in zip(items, answers):
        results = answer["results"]
        if "before" in item and all(r["ok"] for r in results[0]):
            # The engine takes this mistake, so there is nothing to correct.
            dropped["mistakes that the engine accepts"] += 1
            continue
        if any(r.get("warnings") for r in results[-1]) and not item.get("warns"):
            dropped["engine warnings, for example thin walls"] += 1
            continue
        if fault := wrong_answer(item, answer):
            bad.append(f"{item['group']}: {item['question']}\n    {fault}\n    {compact(item['commands'])[:400]}\n    {compact(results[-1])[:400] if results else ''}")
            continue
        rows.append(row(item, answer))
    print(f"{len(items)} questions, {len(rows)} rows. Left out: {dict(dropped)}")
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
             "with an error that is corrected": sum("returned ok=false" in m["content"] for r in rows for m in r["messages"]), "longest, in characters": sizes[-1], "half are under, in characters": sizes[len(sizes) // 2]}
    (HERE / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
