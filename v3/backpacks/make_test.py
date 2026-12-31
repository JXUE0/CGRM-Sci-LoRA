"""Write test.jsonl from test_questions.py, after checking each answer.

    python v3/backpacks/make_test.py

Python solves each command, the engines answer it, and both have to say what was worked out by hand. Then the grader has to
call each reference right, and wrong when it gets a fault. If something fails, nothing is written.
"""
from __future__ import annotations

import copy
import json
from collections import Counter

from grade import grade, worth_telling
from lab import HERE, packs_for, ran, run
from solve import solve_csp, solve_graph, solve_theory, solve_truth, derived
from test_questions import ITEMS

OPPOSITE = {"entails": "conclusion", "tautology": "formula", "equivalent": "rhs", "sat": "formula"}


def by_python(command: dict) -> str | None:
    op = command["op"]
    if op in OPPOSITE:
        return solve_truth(command)
    if op == "deduce":
        return "derived" if derived(command) else "not_derived"
    return {"csp": solve_csp, "graph": solve_graph, "theory": solve_theory}[op](command) if op != "hoare" else None


def faults(item: dict) -> list[list[dict]]:
    """The commands of an item with something wrong in each copy."""
    commands, out = item["commands"], []

    def change(f) -> None:
        copied = copy.deepcopy(commands)
        f(copied[-1])
        out.append(copied)
    op = commands[-1]["op"]
    if op in ("entails", "equivalent", "sat") and item["answer"]["verdict"] != "premises_contradict":
        change(lambda c: c.update({OPPOSITE[op]: f"({c[OPPOSITE[op]]}) && extra"}))
    if op == "entails" and len(commands[-1]["premises"]) > 1:
        change(lambda c: c["premises"].pop())
    if op == "csp" and commands[-1]["constraints"]:
        change(lambda c: c["constraints"].pop())
    if op == "graph":
        change(lambda c: c["edges"].pop())
    if op == "deduce":
        change(lambda c: c["facts"].pop(0))
    if op == "theory":
        change(lambda c: c["axioms"].pop())
    if op == "hoare":
        change(lambda c: c.update(ensures=["result == result"]))
        change(lambda c: c.update(inputs={k: [v[0], v[1] - 1] for k, v in c["inputs"].items()}))
    if op == "eval":
        change(lambda c: c.update(code=f"2*({c['code']})"))
    if op == "audio" and "bpm" in commands[-1]:
        change(lambda c: c.update(bpm=c["bpm"] + 20))
        change(lambda c: (c.get("tracks") or [c])[0].update(pattern=(c.get("tracks") or [c])[0]["pattern"] + " C2:1"))
    elif op == "audio":
        change(lambda c: c.update(duration_s=c["duration_s"] + 1))
    if op == "solid":
        change(lambda c: (c.pop("parts", None), c.update(root={"op": "sphere", "diameter": 18})))
        if "material" in commands[-1]:
            change(lambda c: c.update(material="carbon_fiber"))
    if op == "figure" and "curve" in item["answer"]:
        change(lambda c: c.update(code=c["code"].replace("curve(", "curve(2+")))
        change(lambda c: c.update(code=c["code"].replace("2)", "3)").replace("10)", "9)")))
    elif op == "figure":
        copied = copy.deepcopy(commands)
        copied[0]["o"][-1] += 1
        out.append(copied)
    if op == "canvas":
        change(lambda c: c.update(code="r=0.5; g=0.5; b=0.5"))
    return out


def check(items: list[dict], packs: list) -> list[str]:
    bad = []
    answers = run(items, packs, [[*([i["before"]] if "before" in i else []), i["commands"]] for i in items])
    trials = []
    for item, pack, answer in zip(items, packs, answers):
        want, results = item["answer"], [r for _, r in ran(answer)][-len(item["commands"]):] if item["commands"] else []
        where = f"{item['id']}: {item['question'][:70]}"
        if failed := [r for r in results if not r["ok"]]:
            bad.append(f"{where}\n    refused: {failed[0].get('error')}")
            continue
        if "contact" not in want and "says" not in want and (warned := [w for r in results for w in worth_telling(r)]):
            bad.append(f"{where}\n    {warned}")
        if "before" in item and all(r["ok"] for r in answer["rounds"][0]["results"]):
            bad.append(f"{where}\n    the engine accepts the command that should be wrong")
        if "verdict" in want:
            solved = by_python(want["command"]) or want["verdict"]
            if not (solved == want["verdict"] == results[-1]["verdict"]):
                bad.append(f"{where}\n    by hand {want['verdict']}, in Python {solved}, the engine {results[-1]['verdict']}")
        if "says" in want:
            continue
        got = grade(item, answer)
        if got != "right":
            bad.append(f"{where}\n    the grader says: {got}. {json.dumps(results[-1], ensure_ascii=False)[:400] if results else ''}")
        if item["commands"]:
            trials += [(item, pack, f) for f in faults(item)]
    seen = Counter()
    for (item, _, commands), answer in zip(trials, run([t[0] for t in trials], [t[1] for t in trials], [[t[2]] for t in trials])):
        got = grade(item, answer)
        seen[got] += 1
        if got == "right":
            bad.append(f"{item['id']}: the grader takes a wrong command. {json.dumps(commands, ensure_ascii=False)[:300]}")
    asked = sum("again" in line or "asks the model for it" in line for a in answers for line in a["log"])
    print(f"In {asked} of them Lab asks for something else after the right commands.")
    print(f"{len(items)} answers checked, and {len(trials)} commands with a fault: {dict(seen)}")
    return bad


def main() -> None:
    items = [{"id": f"b{k:03}", **item} for k, item in enumerate(ITEMS, 1)]
    routed = packs_for(items)
    missed = [i for i, (_, chosen) in zip(items, routed) if i["answer"].get("pack") not in (None, "picture", *chosen)]
    bad = check(items, [p for p, _ in routed])
    print(f"Lab doesn't choose the backpack by itself in {len(missed)} questions:")
    for i in missed:
        print(f"  {i['answer']['pack']:8} {i['question']}")
    if bad:
        raise SystemExit(f"\n{len(bad)} faults:\n" + "\n".join(bad))
    with (HERE / "test.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)


if __name__ == "__main__":
    main()
