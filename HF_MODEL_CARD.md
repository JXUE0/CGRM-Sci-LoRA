---
license: mit
base_model: Qwen/Qwen2.5-3B-Instruct
datasets:
- XueStudios/CGRM-Sci-Dataset
language:
- en
library_name: peft
tags:
- lora
- qlora
- neuro-symbolic
- scientific-computing
- clifford-algebra
- si-units
- cgrm
---

# CGRM-Sci-LoRA (Qwen2.5-3B-Instruct Adapter)

**CGRM-Sci-LoRA** is a lightweight LoRA adapter (`r=16, alpha=32`, 59.9 MB) trained on **2,000 CGRM-verified scientific examples** so `Qwen/Qwen2.5-3B-Instruct` acts as a deterministic semantic compiler for the [CGRM v1.2.0](https://github.com/JXUE0/CGRM) `float64` scientific verifier.

Instead of guessing physics/chemistry calculations in Chain-of-Thought, the adapter compiles scientific prompts into exact `<cgrm>...</cgrm>` commands (SI units, CODATA 2022 constants, IUPAC 118-element `molar_mass()`, `Cl(0,0,1)` dual error propagation, `solve()`, and `integrate()`) while remaining **passive** (zero `<cgrm>` calls) on conceptual chat.

## Training Metrics (NVIDIA L4, 3 Epochs, 4-bit QLoRA)

| Epoch | Training Loss | Validation Loss | Mean Token Accuracy |
| :---: | :---: | :---: | :---: |
| 1 | `0.2247` | `0.2237` | `91.45%` |
| 2 | `0.1990` | `0.2098` | `91.86%` |
| 3 | **`0.1988`** | **`0.2084`** | **`91.93%`** |

## Head-to-Head Benchmark (AMD Radeon RX 7800 XT, 22 Stratified Unseen Cases across 11 Categories)

| Model | Valid `<cgrm>` JSON | Exact SI Unit | **Exact `float64` + Guardrails** | Passive (0 False Triggers) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B-Instruct` (Base, no LoRA)** | 13 / 20 (65.0%) | 4 / 20 (20.0%) | **0 / 20 (`0.0%`)** | 2 / 2 (`100%`) |
| **`Qwen2.5-3B + CGRM-Sci-LoRA`** | **20 / 20 (`100.0%`)** | **18 / 20 (`90.0%`)** | **16 / 20 (`80.0%`)** | **2 / 2 (`100%`)** |

## Unseen Verification Results (Executed Against Real CGRM v1.2.0 Kernel)

| Unseen Prompt | Emitted `<cgrm>` | Real CGRM `float64` Output |
| :--- | :--- | :--- |
| Pendulum `L = 88.5 +/- 0.3 cm` under `g_0` | `assert(L, 88.5, err=0.3, unit="cm")` + `2*pi*sqrt(L/g_0)` | **`1.887518 ± 0.003199 s`** (`0.15 ms`) |
| RMS speed of `O2` at `T = 40 degC` | `assert(T, 40, unit="degC")` + `sqrt(3*R_gas*T/molar_mass(O2))` | **`494.074581 m/s`** (`0.087 ms`) |
| Dimensional trap `d = 12 m`, `t = 3 s`, `d + t` | `assert(d,12,m)` + `assert(t,3,s)` + `d + t` | **`ERR_DIMENSION_MISMATCH`** (`[m]` vs `[s]`) |
| Conceptual question (Avogadro constant) | *(none — passive fast-path)* | **0 false triggers** |

## Quick Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "XueStudios/CGRM-Sci-LoRA")
tokenizer = AutoTokenizer.from_pretrained("XueStudios/CGRM-Sci-LoRA")
```

Run the full interactive loop with the native Rust verifier (`cgrm.exe`) via [`JXUE0/CGRM-Sci-LoRA`](https://github.com/JXUE0/CGRM-Sci-LoRA) (`python demo_local.py`).

## Links
- **Verifier Core & Rust Binary (`cgrm.exe`):** https://github.com/JXUE0/CGRM
- **Training & Eval Repo:** https://github.com/JXUE0/CGRM-Sci-LoRA
- **Verified Dataset:** https://huggingface.co/datasets/XueStudios/CGRM-Sci-Dataset
- **Live Cloud Arena:** https://cgrm.xuestudios.com/#arena
