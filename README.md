<p align="left">
  <img src="assets/cgrm-sci-lora-logo.svg" alt="CGRM-Sci-LoRA Logo" width="56" height="56" align="left" style="margin-right: 14px;" />
</p>

# CGRM-Sci-LoRA

[![HF Adapter](https://img.shields.io/badge/Hugging%20Face-XueStudios%2FCGRM--Sci--LoRA-0F5C5C?style=flat-square)](https://huggingface.co/XueStudios/CGRM-Sci-LoRA)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-CGRM--Sci--Dataset-0F5C5C?style=flat-square)](https://huggingface.co/datasets/XueStudios/CGRM-Sci-Dataset)
[![CGRM Core](https://img.shields.io/badge/Verifier-CGRM%20v1.2.0-B43E2F?style=flat-square)](https://github.com/JXUE0/CGRM)
[![License: MIT](https://img.shields.io/badge/License-MIT-12151C?style=flat-square)](LICENSE)

> **Trained Adapter:** [XueStudios/CGRM-Sci-LoRA](https://huggingface.co/XueStudios/CGRM-Sci-LoRA) · **Verified Dataset:** [XueStudios/CGRM-Sci-Dataset](https://huggingface.co/datasets/XueStudios/CGRM-Sci-Dataset) · **CGRM Core (`cgrm.exe`):** [JXUE0/CGRM](https://github.com/JXUE0/CGRM) · **Live Arena:** [cgrm.xuestudios.com/#arena](https://cgrm.xuestudios.com/#arena)

Verified synthetic dataset generator, 4-bit QLoRA fine-tuning pipeline, and evaluation harness that turns **`Qwen/Qwen2.5-3B-Instruct`** into a high-precision **semantic compiler** for the [CGRM v1.2.0](https://github.com/JXUE0/CGRM) deterministic `float64` + SI scientific verifier.

---

## Empirical Results (AMD Radeon RX 7800 XT — 22 Stratified Unseen Cases, 11 Categories)

Every model output was executed against the real CGRM v1.2.0 `float64` + SI dimensional engine ([`data/benchmark_base_vs_lora.json`](data/benchmark_base_vs_lora.json)):

| Model | Valid `<cgrm>` JSON | Exact SI Unit | **Exact `float64` + Guardrails** | Passive (0 False Triggers) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B-Instruct` (Base, no LoRA)** | 13 / 20 (65.0%) | 4 / 20 (20.0%) | **0 / 20 (`0.0%`)** | 2 / 2 (`100%`) |
| **`Qwen2.5-3B + CGRM-Sci-LoRA`** | **20 / 20 (`100.0%`)** | **18 / 20 (`90.0%`)** | **16 / 20 (`80.0%`)** | **2 / 2 (`100%`)** |

### Training Curve — v2 Unified `Sci + Canvas` (`Qwen2.5-Coder-7B-Instruct`, NVIDIA A100 40GB, 3 Epochs, QLoRA `r=32, alpha=64`, 3,200 Bilingual Examples)

| Epoch | Training Loss | Validation Loss | Mean Token Accuracy |
| :---: | :---: | :---: | :---: |
| 1 | `0.0538` | `0.0543` | `97.92%` |
| 2 | `0.0516` | `0.0510` | `98.03%` |
| **3** | **`0.0508`** | **`0.0506`** | **`98.05%`** |

- **Unseen 6-prompt bilingual smoke test:** **6 / 6 (`100%`)** — exact EN pendulum + RSS, ES O₂ RMS speed, combined RC circuit `assert + eval + Level-2 Canvas`, ES solar system `fbm + orbits + arrow`, ES `d + t` dimensional guardrail, and ES passive conceptual (0 false triggers).
- **Artifacts:** `162 MB` LoRA adapter (`XueStudios/CGRM-Unified-LoRA-v2`) + `4.68 GB` merged **`Q4_K_M` GGUF** (`XueStudios/CGRM-Unified-7B-v2-GGUF`) ready for local Ollama / `llama.cpp` / **`CGRM-Lab`**.

### Training Curve — v1 `CGRM-Sci-LoRA` (NVIDIA L4, 3 Epochs, QLoRA `r=16, alpha=32`, 2,000 Verified Examples)

| Epoch | Training Loss | Validation Loss | Mean Token Accuracy |
| :---: | :---: | :---: | :---: |
| 1 | `0.2247` | `0.2237` | `91.45%` |
| 2 | `0.1990` | `0.2098` | `91.86%` |
| 3 | **`0.1988`** | **`0.2084`** | **`91.93%`** |

---

## Quickstart

### 1. Run Interactive Verified Chat Locally (`demo_local.py`)
```bash
pip install -r requirements.txt
python demo_local.py --adapter XueStudios/CGRM-Sci-LoRA --cgrm-exe ../CGRM/cgrm-rs/target/release/cgrm.exe
```

### 2. Reproduce Dataset & Training (Local GPU or Google Colab Pro)
- **v2 Unified `Sci + Canvas` (`Qwen/Qwen2.5-Coder-7B-Instruct`, Bilingual EN+ES + GGUF Export):**
  - Open [`CGRM_Unified_LoRA_v2_Colab.ipynb`](CGRM_Unified_LoRA_v2_Colab.ipynb) on Google Colab Pro (**A100** ~15–20 min or **L4** ~45–60 min).
  - Pre-verified dataset in [`data_v2/`](data_v2/dataset_stats.json): **3,200 train + 320 eval** bilingual examples (`2,193` EN / `1,327` ES), 100% verified against `CGRMEngine` (`2,421` sci ops) and pure-Rust `CGRM-Lab` `compile_canvas_dsl` (`1,687 / 1,687` shaders, `0` errors; max `2,099` Qwen2.5 BPE tokens).
  - Regenerate locally:
    ```bash
    python generate_unified_dataset_v2.py --cgrm-repo ../CGRM --n-train 3200 --n-eval 320 --out-dir data_v2
    ```
  - Includes optional 1-click **FP16 merge + `Q4_K_M` GGUF export (~4.7 GB)** for direct local use in **Ollama / `llama.cpp` / `CGRM-Lab`**.
- **v1 `CGRM-Sci-LoRA` (`Qwen/Qwen2.5-3B-Instruct`):**
  - **Colab Pro (1-click):** open [`CGRM_Sci_LoRA_Colab.ipynb`](CGRM_Sci_LoRA_Colab.ipynb) on an L4/A100 GPU.
  - **Local CLI:**
    ```bash
    python generate_dataset.py --cgrm-repo ../CGRM --n-train 2000 --n-eval 200
  python train_lora.py --model Qwen/Qwen2.5-3B-Instruct --epochs 3 --rank 16 --output ./out/cgrm-sci-lora
  python benchmark_base_vs_lora.py
  ```

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `generate_dataset.py` | Generates 2,200 examples across 11 scientific & guardrail categories, 100% verified against CGRM `float64` + SI. |
| `train_lora.py` | 4-bit QLoRA training script (`peft` + `trl` + `bitsandbytes`). |
| `CGRM_Sci_LoRA_Colab.ipynb` | Ready-to-run Google Colab Pro training & Hugging Face upload notebook. |
| `demo_local.py` | Interactive end-to-end chat (`Qwen2.5-3B` + `CGRM-Sci-LoRA` + `cgrm.exe`). |
| `benchmark_base_vs_lora.py` | Stratified head-to-head benchmark comparing Base vs. LoRA on unseen cases. |
| `eval_lora.py` | Evaluates any OpenAI-compatible endpoint against `data/eval.jsonl`. |
| `data/` | `train.jsonl` (2,000), `eval.jsonl` (200), `dataset_stats.json`, and `benchmark_base_vs_lora.json`. |

## License

[MIT License](LICENSE) — Xue Studios.
