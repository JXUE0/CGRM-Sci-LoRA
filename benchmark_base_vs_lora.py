"""Head-to-head benchmark on local GPU: Base Qwen2.5-3B-Instruct vs. Base + XueStudios/CGRM-Sci-LoRA."""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

TAG_RX = re.compile(r"<cgrm>(.*?)</cgrm>", re.DOTALL)


def eval_model(
    label: str,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    engine_cls: Any,
    model_cls: Any,
) -> dict[str, Any]:
    sci_total = sci_syntax = sci_unit = sci_exact = 0
    passive_total = passive_clean = 0
    t0 = time.perf_counter()
    samples: list[dict[str, Any]] = []

    for row in rows:
        msgs = row["messages"][:2]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=180, do_sample=False)
        text = tokenizer.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        m = TAG_RX.search(text)

        if row["category"] == "passive_conceptual":
            passive_total += 1
            if m is None:
                passive_clean += 1
            continue

        sci_total += 1
        syntax_ok = unit_ok = val_ok = False
        got_last: dict[str, Any] | None = None
        if m:
            try:
                cmds = json.loads(m.group(1).strip())
                if isinstance(cmds, dict):
                    cmds = [cmds]
                if isinstance(cmds, list) and cmds:
                    syntax_ok = True
                    eng = engine_cls(model_cls(dim=16))
                    results = [eng.execute_json(json.dumps(c)) for c in cmds]
                    got_last = results[-1]
                    gt_res = json.loads(row["messages"][3]["content"].removeprefix("<res>").removesuffix("</res>"))
                    gt_last = gt_res[-1]
                    if got_last.get("unit") == gt_last.get("unit"):
                        unit_ok = True
                    if not gt_last["ok"]:
                        val_ok = (not got_last["ok"]) and (got_last.get("code") == gt_last.get("code"))
                    elif got_last["ok"] and isinstance(got_last.get("value"), (int, float)):
                        val_ok = math.isclose(
                            float(got_last["value"]),
                            float(gt_last["value"]),
                            rel_tol=1e-4,
                            abs_tol=1e-9,
                        )
            except Exception:
                pass
        if syntax_ok:
            sci_syntax += 1
        if unit_ok:
            sci_unit += 1
        if val_ok:
            sci_exact += 1
        if len(samples) < 4:
            samples.append({
                "category": row["category"],
                "syntax_ok": syntax_ok,
                "unit_ok": unit_ok,
                "val_ok": val_ok,
                "out": text[:160],
            })

    dt = time.perf_counter() - t0
    return {
        "label": label,
        "elapsed_s": round(dt, 2),
        "sci_total": sci_total,
        "sci_syntax_ok": sci_syntax,
        "sci_unit_ok": sci_unit,
        "sci_exact_ok": sci_exact,
        "sci_exact_pct": round(100.0 * sci_exact / max(1, sci_total), 1),
        "passive_total": passive_total,
        "passive_clean": passive_clean,
        "samples": samples,
    }


def main() -> None:
    env_src = os.environ.get("CGRM_SRC_DIR")
    sibling_src = Path(__file__).resolve().parent.parent / "CGRM" / "src"
    if env_src and Path(env_src).is_dir():
        sys.path.insert(0, env_src)
    elif sibling_src.is_dir():
        sys.path.insert(0, str(sibling_src))
    from cgrm.engine import CGRMEngine
    from cgrm.model import CGRMCompleteModel

    eval_rows = [
        json.loads(line)
        for line in Path("data/eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Stratified sample: up to 2 examples per category (22 examples covering all 11 categories)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in eval_rows:
        by_cat.setdefault(r["category"], []).append(r)
    selected: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        selected.extend(by_cat[cat][:2])
    print(f"Selected {len(selected)} stratified unseen eval cases across {len(by_cat)} categories.")

    base_id = "Qwen/Qwen2.5-3B-Instruct"
    adapter_id = "XueStudios/CGRM-Sci-LoRA"
    tokenizer = AutoTokenizer.from_pretrained(adapter_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, device_map="auto")
    base_model.eval()

    res_base = eval_model("Qwen2.5-3B (Base, No LoRA)", base_model, tokenizer, selected, CGRMEngine, CGRMCompleteModel)
    print("\n=== BASE RESULT ===")
    print(json.dumps(res_base, indent=2))

    lora_model = PeftModel.from_pretrained(base_model, adapter_id)
    lora_model.eval()
    res_lora = eval_model("Qwen2.5-3B + CGRM-Sci-LoRA", lora_model, tokenizer, selected, CGRMEngine, CGRMCompleteModel)
    print("\n=== LORA RESULT ===")
    print(json.dumps(res_lora, indent=2))

    Path("data/benchmark_base_vs_lora.json").write_text(
        json.dumps({"base": res_base, "lora": res_lora}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
