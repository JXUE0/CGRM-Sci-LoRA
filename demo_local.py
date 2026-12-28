"""Interactive end-to-end demo: Qwen2.5-3B-Instruct + XueStudios/CGRM-Sci-LoRA + CGRM v1.2.0 verifier."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

TAG_RX = re.compile(r"<cgrm>(.*?)</cgrm>", re.DOTALL)

SYSTEM_PROMPT = (
    "CGRM scientific verifier backpack is active. For exact float64 math, SI unit validation, "
    "CODATA 2022 constants (c_0, h_planck, hbar, k_B, N_A, R_gas, e_charge, G_grav, g_0, pi), "
    "IUPAC molar_mass(Formula), Cl(0,0,1) error propagation, solve(expr,var,x0), integrate(expr,var,a,b), "
    "or u32 bitwise ops, emit a JSON array of commands inside <cgrm>...</cgrm> and stop. "
    "You will receive exact verified outputs in <res>...</res>; then write your concise final answer. "
    "For purely conceptual or non-computational questions, answer directly without <cgrm>."
)


def run_cgrm_commands(cmds: list[dict], cgrm_exe: Path | None, cgrm_repo: Path) -> list[dict]:
    if cgrm_exe and cgrm_exe.exists():
        p = subprocess.run(
            [str(cgrm_exe), "exec", json.dumps(cmds)],
            capture_output=True,
            text=True,
            check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            return json.loads(p.stdout)
    cgrm_src = cgrm_repo.resolve() / "src"
    if str(cgrm_src) not in sys.path:
        sys.path.insert(0, str(cgrm_src))
    from cgrm.engine import CGRMEngine
    from cgrm.model import CGRMCompleteModel

    eng = CGRMEngine(CGRMCompleteModel(dim=16))
    return [eng.execute_json(json.dumps(c)) for c in cmds]


def generate_reply(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int = 220) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inp = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Qwen2.5-3B + CGRM-Sci-LoRA + CGRM verifier demo.")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default="XueStudios/CGRM-Sci-LoRA")
    ap.add_argument("--cgrm-repo", default="../CGRM")
    ap.add_argument("--cgrm-exe", default="../CGRM/cgrm-rs/target/release/cgrm.exe")
    args = ap.parse_args()

    print(f"Loading {args.base_model} + {args.adapter}...")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    print("Ready! Type a scientific question (or 'exit').\n")

    cgrm_exe = Path(args.cgrm_exe)
    cgrm_repo = Path(args.cgrm_repo)

    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break

        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
        turn1 = generate_reply(model, tokenizer, msgs)
        m = TAG_RX.search(turn1)
        if not m:
            print(f"[PASSIVE] {turn1}\n")
            continue

        print(f"[CGRM COMPILED] {turn1}")
        cmds = json.loads(m.group(1).strip())
        if isinstance(cmds, dict):
            cmds = [cmds]
        res = run_cgrm_commands(cmds, cgrm_exe, cgrm_repo)
        res_str = json.dumps(res, separators=(",", ":"))
        print(f"[CGRM EXACT]    <res>{res_str}</res>")

        msgs.append({"role": "assistant", "content": turn1})
        msgs.append({"role": "user", "content": f"<res>{res_str}</res>"})
        final = generate_reply(model, tokenizer, msgs)
        print(f"CGRM-Sci> {final}\n")


if __name__ == "__main__":
    main()
