"""Draw every plot of the test and of the training data with CGRM-Canvas's own program, to know that they can be drawn.

    python v3/check_figures.py --cgrm-figure ../CGRM-Canvas/figure/target/release/cgrm-figure
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from common import HERE, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cgrm-figure", type=Path, required=True)
    args = ap.parse_args()

    guide = subprocess.run([args.cgrm_figure, "guide"], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    if guide.strip() != (HERE / "figure_guide.md").read_text(encoding="utf-8").strip():
        raise SystemExit("cgrm-figure has new instructions. Copy them to v3/figure_guide.md and make the data again.")

    payloads = [json.dumps(r["commands"]) for r in read_jsonl(HERE / "test.jsonl") if r["group"] == "plot"]
    for name in ("train", "valid"):
        payloads += [re.search(r"<cgrm>(.*)</cgrm>", r["messages"][2]["content"])[1] for r in read_jsonl(HERE / f"{name}.jsonl") if r["group"] == "plot"]
    refused = 0
    for payload in payloads:
        done = subprocess.run([args.cgrm_figure, "-"], input=payload, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            refused += 1
            print(f"{payload}\n    {done.stdout.strip()}")
    print(f"{len(payloads) - refused} of {len(payloads)} plots are drawn")
    raise SystemExit(refused > 0)


if __name__ == "__main__":
    main()
