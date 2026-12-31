<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cgrm-sci-lora-logo-dark.svg" />
    <img src="assets/cgrm-sci-lora-logo.svg" alt="CGRM-Sci-LoRA" width="72" height="72" />
  </picture>
</p>

# CGRM-Sci-LoRA: a small model that hands its math to CGRM

It teaches a small language model, `Qwen2.5-3B-Instruct`, to write a science question as commands. [CGRM](https://github.com/Xue-Studios/CGRM) runs them and returns the number.

<img src="assets/pendulum.png" alt="A pendulum is 88.5 ± 0.3 cm long. What is its period? The small model writes two commands, and CGRM calculates 1.888 ± 0.003 seconds" width="600" />

*A question from its first tests, in fewer words.*

**[Adapter](https://huggingface.co/XueStudios/CGRM-Sci-LoRA)** | **[Dataset](https://huggingface.co/datasets/XueStudios/CGRM-Sci-Dataset)** | **[CGRM](https://github.com/Xue-Studios/CGRM)** | [Apache License 2.0](LICENSE), [not the model](#license)

The adapter is a 60 MB file that goes on top of the model. This repository has the data, the training, the test and a demo.

---

## Try it

You need Python, [CGRM](https://github.com/Xue-Studios/CGRM) beside this folder and, to wait less, a GPU. The first run downloads the 3B model, whose license allows [research and evaluation only](#license).

```bash
git clone https://github.com/Xue-Studios/CGRM
pip install ./CGRM
git clone https://github.com/Xue-Studios/CGRM-Sci-LoRA && cd CGRM-Sci-LoRA
pip install -r requirements.txt
python demo_local.py
```

Ask for something like *the period of a pendulum of 88.5 ± 0.3 cm*. The demo shows the commands that the model wrote, the result from CGRM and the final answer.

---

## What the test showed

The same 22 questions, with and without the adapter:

| | Without it | With it |
| :--- | ---: | ---: |
| Commands that can be read | 13 of 20 | 20 of 20 |
| Right unit | 4 of 20 | 18 of 20 |
| **Right result, or the right refusal** | **0 of 20** | **16 of 20** |
| No commands when none are needed | 2 of 2 | 2 of 2 |

Read it with four limits in mind:

- **It measures the format.** The model without the adapter was asked for commands and never shown how to write them.
- **The questions are of known kinds.** The 20 calculations have the wording of the training questions, with other numbers. The two without a calculation appear in the training data word for word.
- **It is a small test.** There are two questions for each of 11 kinds.
- **It used the engine of CGRM 1.2.0.** The test hasn't been repeated with a later one.

It ran on an AMD Radeon RX 7800 XT. The totals and four answers of each side are in [`data/benchmark_base_vs_lora.json`](data/benchmark_base_vs_lora.json).

---

## The data

There are 2,000 questions for training and 200 for testing, in English, made by [`generate_dataset.py`](generate_dataset.py). They cover pendulums, gravity, photons, gases, moles, motion, equations, integrals, mismatched units, impossible temperatures and questions that need no calculation.

CGRM calculated every result. After the corrections to its engine in December 2026, all 2,089 calculations still give the same result. To check it yourself:

```bash
python check_dataset.py --cgrm-repo ../CGRM
```

## Train it again

With an NVIDIA GPU, or on Google Colab with [`CGRM_Sci_LoRA_Colab.ipynb`](CGRM_Sci_LoRA_Colab.ipynb):

```bash
python generate_dataset.py --cgrm-repo ../CGRM --n-train 2000 --n-eval 200
python train_lora.py --model Qwen/Qwen2.5-3B-Instruct --epochs 3 --rank 16 --output ./out/cgrm-sci-lora
python benchmark_base_vs_lora.py
```

The first command writes over the files in `data/`. The last one tests the adapter on Hugging Face, not the one that you just trained.

---

## More detail

<details>
<summary><strong>How the training went</strong></summary>

Three passes over the data on an NVIDIA L4, with 4-bit QLoRA (`r=16`, `alpha=32`):

| Pass | Training loss | Validation loss | Token accuracy |
| :---: | ---: | ---: | ---: |
| 1 | 0.2247 | 0.2237 | 91.45% |
| 2 | 0.1990 | 0.2098 | 91.86% |
| 3 | 0.1988 | 0.2084 | 91.93% |

Token accuracy counts pieces of text, not right answers.

</details>

<details>
<summary><strong>A second version, in progress</strong></summary>

Version 2 starts from `Qwen2.5-Coder-7B-Instruct`, understands English and Spanish, and also writes drawings for [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab). It has 3,200 questions for training and 320 for testing, in [`data_v2/`](data_v2/dataset_stats.json). The adapter isn't public.

It was trained on an NVIDIA A100 with 4-bit QLoRA (`r=32`, `alpha=64`):

| Pass | Training loss | Validation loss | Token accuracy |
| :---: | ---: | ---: | ---: |
| 1 | 0.0538 | 0.0543 | 97.92% |
| 2 | 0.0516 | 0.0510 | 98.03% |
| 3 | 0.0508 | 0.0506 | 98.05% |

These figures are better than they should be: 150 of the 320 test questions are also in the training data. It answered six questions tried by hand, and one of those was in the training data too. It needs a test with new questions before any comparison.

To train it, open [`CGRM_Unified_LoRA_v2_Colab.ipynb`](CGRM_Unified_LoRA_v2_Colab.ipynb) on Google Colab. It can also save the model as a GGUF file of about 4.7 GB for Ollama or `llama.cpp`.

</details>

<details>
<summary><strong>A third version, ready to train</strong></summary>

[`v3/`](v3/README.md) has new data and a test of 160 questions that no training data contain. Version 1 gets 33 of the 154 without plots.

[`v3/backpacks/`](v3/backpacks/README.md) teaches a model to use the backpacks of [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab): calculations, logic, sound, 3D pieces, drawings and pictures. It has 5,941 examples and a second test, of 134 questions. Nobody has trained version 3 yet.

</details>

<details>
<summary><strong>What each file does</strong></summary>

| File | What it does |
| :--- | :--- |
| `demo_local.py` | Chat with the model, the adapter and CGRM. |
| `benchmark_base_vs_lora.py` | The test above. |
| `eval_lora.py` | Tests any model behind an OpenAI-compatible server. |
| `check_dataset.py` | Runs every calculation of the data again and compares the results. |
| `generate_dataset.py`, `train_lora.py` | The data and the training of version 1. |
| `generate_unified_dataset_v2.py` | The data of version 2. |
| `HF_MODEL_CARD.md`, `HF_DATASET_CARD.md` | The text of the two Hugging Face pages. |
| `HF_MODEL_NOTICE.txt` | The `NOTICE` file of the adapter on Hugging Face. |

</details>

---

## License

The code and the data are under the [Apache License 2.0](LICENSE), with a [notice](NOTICE). Version 1.0.0 was published under the MIT License, and stays under it.

**The model has another license.** The adapter was trained on `Qwen2.5-3B-Instruct`, which is under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE): research and evaluation only, with no commercial use unless Alibaba Cloud gives you a license. Built with Qwen.

By [Xue Studios](https://xuestudios.com/). Related projects: [CGRM](https://github.com/Xue-Studios/CGRM) (the calculator), [CGRM-Canvas](https://github.com/Xue-Studios/CGRM-Canvas) (plots and pictures from formulas) and [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab) (desktop app).
