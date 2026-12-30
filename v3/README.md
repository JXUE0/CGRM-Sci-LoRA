# Version 3: a test first, then the data

Versions 1 and 2 were tested with questions from their own training data: the same wording with other numbers, and in version 2 almost half of them word for word. Version 3 starts with a test that no training data contain. It also covers what CGRM learned since: lists of data, statistics, fits, hypothesis tests, more functions and plots.

**No small model passes the test without training.** The best one gets 97 of 154, and the published adapter (version 1) gets 33.

| Model | Right, of 154 | English | Spanish | License |
| :--- | ---: | ---: | ---: | :--- |
| Qwen3.5-9B, no adapter | 97 (63%) | 56 of 91 | 41 of 63 | Apache 2.0 |
| Qwen2.5-Coder-7B-Instruct, no adapter* | 91 (59%) | 56 of 91 | 35 of 63 | Apache 2.0 |
| Qwen3-4B, no adapter | 72 (47%) | 46 of 91 | 26 of 63 | Apache 2.0 |
| Qwen2.5-3B-Instruct, no adapter | 49 (32%) | 34 of 91 | 15 of 63 | Qwen Research, not for commercial use |
| Qwen2.5-3B-Instruct with the version 1 adapter | 33 (21%) | 20 of 91 | 13 of 63 | Qwen Research, not for commercial use |

\* Measured before three of the questions were reworded.

The models without an adapter had the website's instructions, and the adapter had its own. The 6 questions about plots are left out, because those instructions don't cover plots. All ran in `llama.cpp`, compressed to 4 bits (the adapter's model, to 8) and without reasoning first. The replies are in [`results/`](results).

- **Where they fail:** units converted by hand on top of CGRM's own conversion, units that CGRM doesn't know (`euros`, `years`), and equations written with `=`.
- **Better instructions could help too:** Qwen3.5-9B wrote no commands in 12 of the 14 questions that CGRM has to refuse. It saw that they had no answer, or gave up. The test counts both as wrong.

## The test

160 questions written by hand, 95 in English and 65 in Spanish, in [`test.jsonl`](test.jsonl).

| Kind | Questions |
| :--- | ---: |
| Physics, chemistry and electricity, with units | 58 |
| Uncertainty | 11 |
| Lists of data, fits and hypothesis tests | 20 |
| Equations, integrals, growth, plain and hexadecimal numbers | 32 |
| Yes or no | 5 |
| No answer: CGRM has to refuse the calculation | 14 |
| Nothing to calculate: the model has to answer in words | 14 |
| Plots | 6 |

Each answer was worked out twice, by CGRM and by Python with SciPy, and the two agree.

A question counts as right when CGRM, running the model's commands, reaches the right number with its unit and, if the question has uncertainties, the right uncertainty. What the model says in its final sentence isn't graded.

### Measure a model

You need Node 22.15 or later, [CGRM](https://github.com/Xue-Studios/CGRM) beside this repository (its `main` branch), and a model behind an OpenAI-compatible server:

```bash
node v3/evaluate.mjs --cgrm-repo ../CGRM --url http://localhost:1337/v1 --model NAME --prompt web
```

| `--prompt` | Instructions that the model gets |
| :--- | :--- |
| `web` | The website's, with worked examples and a second try. Use it for a model without an adapter. |
| `proxy` | What `cgrm proxy` sends. The version 3 data have it, so use it for that adapter. Only this one asks for plots. |
| `v1`, `v2` | Those of the older adapters. |

Add `--every 8` for a quick look with 20 questions, `--no-think` for a model that reasons first, and `--again` to grade saved replies. Every reply goes to `v3/results`.

## The data

3,268 examples for training and 200 for validation, half in each language. They come from 190 kinds of question with 1,142 sentences written by hand. Numbers, units and the way of writing them change each time: `3.5 kW`, `3500 watts`, `3,5 kW`.

- **Answers:** CGRM calculated all of them, and Python worked out each one again. One difference stops the script.
- **Refusals:** in one example of ten the calculation has no answer, such as 5 kg + 3 m. The model writes it as asked and explains why CGRM refuses.
- **Instructions:** the ones that `cgrm proxy` sends, so an adapter trained with these data works with it. In the examples with a plot they also have the guide of [`cgrm-figure`](https://github.com/Xue-Studios/CGRM-Canvas/tree/main/figure). `cgrm proxy` can't draw those plots yet.

### Is the test in the data?

```bash
python v3/check_overlap.py
```

| Test | Training data | Same text | Same wording |
| :--- | :--- | ---: | ---: |
| Version 1, 200 questions | version 1 | 13 | 200 |
| Version 2, 320 questions | version 2 | 150 | 320 |
| **Version 3, 160 questions** | **versions 1, 2 and 3** | **0** | **0** |

*Same wording* compares the questions after replacing numbers, units and formulas with marks. The script also looks for questions that share more than half of their groups of three words, and finds none. The kinds of calculation do repeat: both the test and the data ask for a kinetic energy, in different words.

## Train

Open [`CGRM_Sci_LoRA_v3_Colab.ipynb`](../CGRM_Sci_LoRA_v3_Colab.ipynb) in Google Colab with an L4 or A100 GPU. It measures the model without an adapter, trains, and measures it again. It starts from `Qwen2.5-Coder-7B-Instruct`, the model of version 2, because its Apache 2.0 license allows commercial use and `Qwen2.5-3B-Instruct`'s doesn't. On your own NVIDIA GPU, with 16 GB or more:

```bash
pip install -U transformers peft trl datasets bitsandbytes accelerate
python v3/train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --output out/cgrm-sci-lora-v3
python v3/serve.py --adapter out/cgrm-sci-lora-v3
node v3/evaluate.mjs --cgrm-repo ../CGRM --url http://localhost:8000/v1 --model adapter-v3 --prompt proxy
```

The model learns only from the commands and the final sentence. In versions 1 and 2 the instructions, the question and CGRM's results counted in the loss too, so their figures can't be compared with these. The training code has run with a tiny model only, to check that it works.

## Make them again

```bash
pip install scipy
python v3/make_test.py --cgrm-repo ../CGRM
python v3/make_train.py --cgrm-repo ../CGRM
```

They write the same files each time. The engine is the one that the website runs, at commit `c38a6bb` of CGRM. On each pull request GitHub repeats all of this, draws the 96 plots and runs the training with a tiny model.

| File | What it has |
| :--- | :--- |
| `test_questions.py`, `make_test.py` | The questions of the test with their answers in Python, and the check against CGRM. |
| `topics.py`, `chat.py`, `quantities.py`, `make_train.py` | The kinds of question, those with nothing to calculate, the numbers and units, and the script that joins them. |
| `engine.mjs`, `evaluate.mjs`, `grade.mjs` | CGRM's engine in Node, the test of a model and how it is graded. |
| `check_overlap.py`, `check_figures.py` | Whether the test is in the data, and whether every plot can be drawn. |
| `train.py`, `serve.py` | The training, and a small server to test the result. |
