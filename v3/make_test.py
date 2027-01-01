"""Write test.jsonl from test_questions.py, after checking every answer in two ways.

    python v3/make_test.py --cgrm-repo ../CGRM

One answer comes from CGRM, which runs the commands. The other one comes from Python or SciPy. If they differ, nothing
is written. The file holds the answer without CGRM's rounding of units: value, SI unit and, if there is one, uncertainty.
It has 8 digits, because NumPy calculates in another order on each kind of processor and the last ones change, most of all
in a fit that goes step by step. Whole numbers keep all of theirs.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from common import HERE, Engine, commands, wording, write_jsonl
from test_questions import ENTRIES


def steady(value: Any) -> Any:
    """The answer with the digits that are the same on every computer."""
    if isinstance(value, float):
        return value if value.is_integer() else float(f"{value:.8g}")
    if isinstance(value, dict):
        return {k: steady(v) for k, v in value.items()}
    return [steady(v) for v in value] if isinstance(value, list) else value


def disagreement(answer: dict[str, Any], results: list[dict[str, Any]]) -> str | None:
    if "none" in answer:
        return None
    failed = next((r for r in results if not r["ok"]), None)
    if "refused" in answer:
        code = failed and failed["code"]
        return None if code in answer["refused"] else f"CGRM says {code or results[-1]}"
    if failed:
        return failed["error"]
    if "plot" in answer:
        return None  # check_figures.py draws them
    last = results[-1]
    if "bool" in answer:
        return None if last.get("value") is answer["bool"] else f"CGRM says {last}"
    got, unit = last.get(answer.get("field", "value")), last.get("unit", "1")
    if not isinstance(got, (int, float)) or not math.isclose(got, answer["value"], rel_tol=answer.get("tolerance", 1e-6)):
        return f"CGRM says {got}, Python says {answer['value']}"
    if unit != answer["unit"]:
        return f"CGRM says [{unit}], the test says [{answer['unit']}]"
    if "err" in answer and not math.isclose(last.get("err_rss", 0), answer["err"], rel_tol=1e-3):
        return f"CGRM says ± {last.get('err_rss')}, Python says ± {answer['err']}"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cgrm-repo", type=Path, default=Path("../CGRM"))
    args = ap.parse_args()

    written = [commands(e["short"]) for e in ENTRIES]
    problems = []
    for entry, results in zip(ENTRIES, Engine(args.cgrm_repo).run(written)):
        problem = disagreement(entry["answer"], results)
        if len(entry["question"]) > 400:
            problem = "The website takes 400 characters at most"
        if problem:
            problems.append(f"{entry['question']}\n    {problem}")
    if len({wording(e["question"]) for e in ENTRIES}) != len(ENTRIES):
        problems.append("Two questions have the same wording.")
    if problems:
        raise SystemExit("\n".join(problems))

    write_jsonl(HERE / "test.jsonl", (
        {"id": f"t{k:03d}", "group": e["group"], "lang": e["lang"], "question": e["question"], "answer": steady(e["answer"]), "commands": c}
        for k, (e, c) in enumerate(zip(ENTRIES, written), 1)))
    print(f"{len(ENTRIES)} questions, and CGRM and Python agree on all of them")


if __name__ == "__main__":
    main()
