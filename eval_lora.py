"""Evaluate any OpenAI-compatible model or LoRA checkpoint on data/eval.jsonl against CGRM."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

TAG_RX = re.compile(r"<cgrm>(.*?)</cgrm>", re.DOTALL)


def _call_chat(endpoint: str, model: str, messages: list[dict[str, str]], api_key: str | None) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 300}).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate CGRM scientific compilation accuracy.")
    ap.add_argument("--cgrm-repo", default="../CGRM")
    ap.add_argument("--eval-file", default="data/eval.jsonl")
    ap.add_argument("--endpoint", default="http://127.0.0.1:1337/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()

    cgrm_src = Path(args.cgrm_repo).resolve() / "src"
    if str(cgrm_src) not in sys.path:
        sys.path.insert(0, str(cgrm_src))
    from cgrm.engine import CGRMEngine
    from cgrm.model import CGRMCompleteModel

    rows = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit]

    sci_total = sci_syntax_ok = sci_unit_ok = sci_val_ok = 0
    passive_total = passive_clean = 0

    for row in rows:
        msgs = row["messages"][:2]
        out = _call_chat(args.endpoint, args.model, msgs, args.api_key)
        match = TAG_RX.search(out)

        if row["category"] == "passive_conceptual":
            passive_total += 1
            if match is None:
                passive_clean += 1
            continue

        sci_total += 1
        if not match:
            continue
        try:
            cmds = json.loads(match.group(1).strip())
            if isinstance(cmds, dict):
                cmds = [cmds]
        except Exception:
            continue
        sci_syntax_ok += 1

        eng = CGRMEngine(CGRMCompleteModel(dim=16))
        results = [eng.execute_json(json.dumps(c)) for c in cmds]
        gt_res = json.loads(row["messages"][3]["content"].removeprefix("<res>").removesuffix("</res>"))
        last_got = results[-1]
        last_gt = gt_res[-1]

        if last_got.get("unit") == last_gt.get("unit"):
            sci_unit_ok += 1
        if not last_gt["ok"]:
            if not last_got["ok"] and last_got.get("code") == last_gt.get("code"):
                sci_val_ok += 1
        elif last_got["ok"] and isinstance(last_got.get("value"), (int, float)):
            if math.isclose(float(last_got["value"]), float(last_gt["value"]), rel_tol=1e-4, abs_tol=1e-9):
                sci_val_ok += 1

    summary = {
        "model": args.model,
        "evaluated": len(rows),
        "sci_total": sci_total,
        "sci_syntax_rate": round(sci_syntax_ok / max(1, sci_total), 4),
        "sci_unit_rate": round(sci_unit_ok / max(1, sci_total), 4),
        "sci_exact_rate": round(sci_val_ok / max(1, sci_total), 4),
        "passive_total": passive_total,
        "passive_no_false_trigger_rate": round(passive_clean / max(1, passive_total), 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
