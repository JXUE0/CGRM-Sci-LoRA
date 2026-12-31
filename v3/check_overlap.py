"""How much of the test is in the training data, by exact text and by wording. Stops with an error if any of it is.

    python v3/check_overlap.py

Three numbers for each set of training questions:

- same text: test questions that are also there, word for word.
- same wording: the same after replacing numbers, units and formulas with marks. It finds a question with new data.
- alike: at least four groups of three words are also in one training question, and they are more than half of the
  shorter of the two. It finds a reworded question.
"""
from __future__ import annotations

import sys

from common import HERE, ROOT, exact, likeness, read_jsonl, shingles, wording

SETS = {"version 1": [ROOT / "data/train.jsonl", ROOT / "data/eval.jsonl"], "version 2": [ROOT / "data_v2/train.jsonl", ROOT / "data_v2/eval.jsonl"],
        "version 3": [HERE / "train.jsonl", HERE / "valid.jsonl"], "the backpacks": [HERE / "backpacks/train.jsonl", HERE / "backpacks/valid.jsonl"]}
TESTS = {"the version 3 test": HERE / "test.jsonl", "the backpacks' test": HERE / "backpacks/test.jsonl"}
LIMIT, SHARED = 0.5, 4


def question(row: dict) -> str:
    return row["question"] if "question" in row else next(m["content"] for m in row["messages"] if m["role"] == "user")


def report(name: str, test: list[str], training: list[str]) -> bool:
    texts, wordings = {exact(q) for q in training}, {wording(q) for q in training}
    pieces = {w: shingles(q) for q in training for w in [wording(q)]}
    alike = []
    for q in test:
        mine = shingles(q)
        near = [w for w in pieces if len(mine & pieces[w]) >= SHARED]
        nearest = max(near, key=lambda w: likeness(mine, pieces[w]), default=None)
        if nearest and likeness(mine, pieces[nearest]) > LIMIT:
            alike.append((q, nearest))
    same_text, same_wording = sum(exact(q) in texts for q in test), sum(wording(q) in wordings for q in test)
    print(f"{name:42}{len(training):6} questions{same_text:6} same text{same_wording:6} same wording{len(alike):6} alike")
    if "-v" in sys.argv:
        for q, nearest in alike:
            print(f"      {q}\n        ~ {nearest}")
    return bool(same_text or same_wording or alike)


def main() -> None:
    bad = False
    for test_name, path in TESTS.items():
        test = [question(r) for r in read_jsonl(path)]
        for name, files in SETS.items():
            bad |= report(f"{test_name} in {name}", test, [question(r) for f in files for r in read_jsonl(f)])
    print("\nThe older tests, measured in the same way:")
    for name, folder in (("version 1", "data"), ("version 2", "data_v2")):
        report(f"{name}: eval in train", [question(r) for r in read_jsonl(ROOT / folder / "eval.jsonl")], [question(r) for r in read_jsonl(ROOT / folder / "train.jsonl")])
    if bad:
        raise SystemExit("\nThe test has questions that are in the training data. Reword them.")


if __name__ == "__main__":
    main()
