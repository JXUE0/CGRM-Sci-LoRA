# Version 3: a test first, then the data

Versions 1 and 2 were tested with questions from their own training data: the same wording with other numbers, and in version 2 almost half of them word for word. Version 3 starts with a test that no training data contain. It also covers what CGRM learned since: lists of data, statistics, fits, hypothesis tests, more functions and plots.

**No small model passes this test without training.** The best one gets 97 of 154, and the published adapter (version 1) gets 33.

| Model | Website's instructions | `cgrm proxy`'s | License |
| :--- | ---: | ---: | :--- |
| Qwen3.5-9B | 97 (63%) | 60 (39%) | Apache 2.0 |
| Qwen2.5-Coder-7B-Instruct | 93 (60%) | 61 (40%) | Apache 2.0 |
| Llama-3.1-8B-Instruct | 77 (50%) | | Llama 3.1 Community |
| Qwen3-4B | 72 (47%) | 34 (22%) | Apache 2.0 |
| Qwen2.5-3B-Instruct | 49 (32%) | 27 (18%) | Qwen Research, not for commercial use |
| Qwen2.5-3B-Instruct with the version 1 adapter | 33 (21%), with its own instructions | | The same |

Right answers of the 154 questions without plots, because the website's instructions don't cover the 6 plots. All the models ran in `llama.cpp`, compressed to 4 bits (the adapter's, to 8) and without reasoning first. The replies are in [`results/`](results).

- **Where they fail:** formulas from physics and chemistry, units converted by hand on top of CGRM's own conversion, and units that CGRM doesn't know (`euros`, `years`).
- **Better instructions aren't enough:** the website's already forbid those conversions and show an example of a sum that CGRM has to refuse. Qwen3.5-9B still wrote no commands in 12 of the 14 questions of that kind.
- **What an adapter has to beat:** 61 with the instructions of `cgrm proxy`, and 97 to be worth more than Qwen3.5-9B on its own.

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
| `proxy` | What `cgrm proxy` sends. Only this one asks for plots. |
| `v1`, `v2` | Those of the older adapters. |

Add `--every 8` for a quick look with 20 questions, `--no-think` for a model that reasons first, and `--again` to grade saved replies. Every reply goes to `v3/results`.

## The data

3,318 examples for training and 192 for validation, half in each language. They come from 193 kinds of question with 1,156 sentences written by hand. Numbers, units and the way of writing them change each time: `3.5 kW`, `3500 watts`, `3,5 kW`.

- **Answers:** CGRM calculated all of them, and Python worked out each one again. One difference stops the script.
- **Rough measurements:** where a formula bends within the error of its data, the answer gives the interval that holds 95% of the results, as CGRM does.
- **Refusals:** in one example of ten the calculation has no answer, such as 5 kg + 3 m. The model writes it as asked and explains why CGRM refuses.
- **Instructions:** the ones that `cgrm proxy` sends. In the examples with a plot they also have the guide of [`cgrm-figure`](https://github.com/Xue-Studios/CGRM-Canvas/tree/main/figure).

**To train, use [`backpacks/`](backpacks/README.md).** It has the same questions with the instructions of [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab), which is where people use a local model, and adds logic, sound, 3D pieces, drawings and pictures.

### Is the test in the data?

```bash
python v3/check_overlap.py
```

| Test | Training data | Same text | Same wording |
| :--- | :--- | ---: | ---: |
| Version 1, 200 questions | version 1 | 13 | 200 |
| Version 2, 320 questions | version 2 | 150 | 320 |
| **Version 3, 160 questions** | **versions 1, 2 and 3, and the backpacks** | **0** | **0** |

*Same wording* compares the questions after replacing numbers, units and formulas with marks. The script also looks for questions that share more than half of their groups of three words, and finds none. The kinds of calculation do repeat: both the test and the data ask for a kinetic energy, in different words.

## Train

Open [`CGRM_Sci_LoRA_v3_Colab.ipynb`](../CGRM_Sci_LoRA_v3_Colab.ipynb) in Google Colab with an A100 GPU, or an L4 for the smaller model. It measures the model without an adapter, trains with the data of [`backpacks/`](backpacks/README.md), and measures it again, always with the instructions of CGRM-Lab. The two best models without training:

| | Qwen2.5-Coder-7B-Instruct | Qwen3.5-9B |
| :--- | :--- | :--- |
| Commercial use | yes, Apache 2.0 | yes, Apache 2.0 |
| Calculations right without training, of 126 | 68 | 82 |
| Refusals right, of 14 | 11 | 1 |
| Size at 4 bits, to use it | 4.7 GB | 5.7 GB |
| Size before compressing, to download and test it | 15.2 GB | 19.3 GB |
| Training | version 2 was trained on it | runs with a tiny copy, slower without an extra library |
| Adapter to GGUF, for `llama.cpp` | works for this family | the current `llama.cpp` image can't convert it yet |

With the instructions of CGRM-Lab, Qwen3.5-9B is well ahead: 215 right answers of the 294 in both tests, against 165 ([all the figures](backpacks/README.md)). That's why the notebook starts from it. Each pass takes about twice as long as its size suggests, because each reply goes in a row of its own. On your own NVIDIA GPU, with 24 GB:

```bash
pip install -U transformers peft datasets bitsandbytes accelerate
python v3/train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --output out/cgrm-sci-lora-v3
python v3/serve.py --adapter out/cgrm-sci-lora-v3
python v3/backpacks/evaluate.py --url http://localhost:8000/v1 --model adapter-v3
python v3/backpacks/evaluate.py --url http://localhost:8000/v1 --model adapter-v3 --calculations --cgrm-repo ../CGRM
```

To use the adapter on a computer without an NVIDIA GPU, convert it for [`llama.cpp`](https://github.com/ggml-org/llama.cpp), which also runs on AMD:

```bash
python convert_lora_to_gguf.py --base-model-id Qwen/Qwen2.5-Coder-7B-Instruct --outtype f16 --outfile lora-v3.gguf out/cgrm-sci-lora-v3
llama-server -hf Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M --lora lora-v3.gguf -c 16384 --port 8000
```

The model learns only from the commands and the final sentence. In versions 1 and 2 the instructions, the question and CGRM's results counted in the loss too, so their figures can't be compared with these. The training code has run with a tiny model only, to check that it works.

## Make them again

```bash
pip install scipy
python v3/make_test.py --cgrm-repo ../CGRM
python v3/make_train.py --cgrm-repo ../CGRM
```

They write the same files each time. The engine is the one that the website runs, at commit `b195796` of CGRM. On each pull request GitHub repeats all of this, draws the 96 plots and runs the training with a tiny model.

| File | What it has |
| :--- | :--- |
| `test_questions.py`, `make_test.py` | The questions of the test with their answers in Python, and the check against CGRM. |
| `topics.py`, `chat.py`, `quantities.py`, `make_train.py` | The kinds of question, those with nothing to calculate, the numbers and units, and the script that joins them. |
| `engine.mjs`, `evaluate.mjs`, `grade.mjs` | CGRM's engine in Node, the test of a model and how it is graded. |
| `check_overlap.py`, `check_figures.py` | Whether the test is in the data, and whether every plot can be drawn. |
| `train.py`, `serve.py` | The training, and a small server to test the result. |
