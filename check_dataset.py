"""Run every calculation of the data files again and compare it with the result that the file holds.

    python check_dataset.py --cgrm-repo ../CGRM

Use it after a change in CGRM's engine, to know whether the data still hold. Drawings are not compared.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

FIELDS = ("ok", "code", "value", "unit", "err_rss")
FILES = ("data/train.jsonl", "data/eval.jsonl", "data_v2/train.jsonl", "data_v2/eval.jsonl")


def block(tag: str, role: str, messages: list[dict[str, str]]) -> list[dict[str, Any]] | None:
    """The first JSON array between <tag> and </tag> that this role wrote."""
    for message in messages:
        found = re.search(rf"<{tag}>(\[.*?\])</{tag}>", message["content"], re.DOTALL)
        if message["role"] == role and found:
            return json.loads(found[1])
    return None


def same(a: Any, b: Any) -> bool:
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12) if numbers else a == b


def differences(commands: list[dict[str, Any]], expected: list[dict[str, Any]], engine: Any) -> list[str]:
    out = []
    for command, want in zip(commands, expected):
        if command.get("op") not in ("assert", "eval"):
            continue
        got = engine.execute_json(json.dumps(command))
        out += [f"{f}: {want[f]!r} in the file, {got.get(f)!r} now" for f in FIELDS if f in want and not same(want[f], got.get(f))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cgrm-repo", type=Path, default=Path("../CGRM"))
    args = ap.parse_args()
    sys.path.insert(0, str(args.cgrm_repo.resolve() / "src"))
    from cgrm.engine import CGRMEngine
    from cgrm.model import CGRMCompleteModel

    failed = 0
    for name in FILES:
        checked = wrong = 0
        for number, line in enumerate(Path(name).read_text(encoding="utf-8").splitlines(), 1):
            messages = json.loads(line)["messages"]
            commands, expected = block("cgrm", "assistant", messages), block("res", "user", messages)
            if commands is None or expected is None or not any(c.get("op") in ("assert", "eval") for c in commands):
                continue
            checked += 1
            found = differences(commands, expected, CGRMEngine(CGRMCompleteModel(dim=16)))
            if found or len(commands) != len(expected):
                wrong += 1
                print(f"{name}:{number}: {'; '.join(found) or 'a different number of results'}")
        failed += wrong
        print(f"{name}: {checked} calculations, {checked - wrong} the same, {wrong} different")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
