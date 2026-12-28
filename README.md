# CGRM-Sci-LoRA

Verified synthetic dataset generator, QLoRA fine-tuning pipeline, and evaluation harness for training compact open-weights LLMs (`Qwen2.5-3B` / `Qwen2.5-7B` / `Qwen3-4B`) to act as **semantic compilers** for the [CGRM v1.2.0](https://github.com/JXUE0/CGRM) deterministic `float64` scientific verifier.

## Why a Separate Repository?

- **[CGRM](https://github.com/JXUE0/CGRM)** is the zero-training, deterministic `float64` / `Cl(0,0,1)` / SI-units / Rust verifier kernel (`~3.3 MB`).
- **CGRM-Sci-LoRA** holds the synthetic data generation, QLoRA training scripts, and evaluation benchmarks so training dependencies (`peft`, `trl`, `bitsandbytes`, `datasets`) never bloat the runtime verifier.

## Pipeline Overview

1. **Generate 100% CGRM-Verified Data (`generate_dataset.py`):**
   Every generated `<cgrm>...</cgrm>` command block is executed against CGRM's real `float64` + SI dimensional engine. Only examples whose outputs verify bit-for-bit are kept, including:
   - SI unit conversions & `Cl(0,0,1)` uncertainty propagation (pendulums, kinematics, energy, gravitation)
   - CODATA 2022 quantum/photonics & fundamental constants
   - IUPAC 118-element `molar_mass()` stoichiometry & kinetic gas theory
   - Dual Newton-Raphson `solve()` & composite Gauss-Legendre `integrate()`
   - **Guardrail self-correction turns** (`ERR_DIMENSION_MISMATCH`, `ERR_PHYSICAL_BOUND`)
   - **Passive fast-path turns** (conceptual questions with zero `<cgrm>` calls)
2. **Train QLoRA Adapter (`train_lora.py`):**
   Fine-tunes a lightweight ~40 MB LoRA (`r=16, alpha=32`) on a single 8–16 GB GPU or Google Colab.
3. **Evaluate (`eval_lora.py`):**
   Measures `<cgrm>` syntax validity, SI unit exactness, numerical accuracy against `float64` ground truth, and passive non-trigger precision.

## Quickstart

```bash
# 1. Generate 2,200 CGRM-verified scientific examples (2,000 train + 200 eval)
python generate_dataset.py --cgrm-repo ../CGRM --n-train 2000 --n-eval 200

# 2. Train QLoRA adapter (requires CUDA GPU)
pip install -r requirements.txt
python train_lora.py --model Qwen/Qwen2.5-3B-Instruct --epochs 3 --rank 16 --output ./out/cgrm-sci-lora

# 3. Optional: Push adapter to Hugging Face
python train_lora.py --model Qwen/Qwen2.5-3B-Instruct --push-to-hub XueStudios/CGRM-Sci-LoRA
```

## License

MIT License — Xue Studios.
