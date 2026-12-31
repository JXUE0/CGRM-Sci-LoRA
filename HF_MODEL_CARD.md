---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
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

# CGRM-Sci-LoRA: a small model that hands its math to CGRM

**Built with Qwen.** For research and evaluation only, not for commercial use: see [License](#license).

This adapter teaches `Qwen/Qwen2.5-3B-Instruct` to write a science question as commands for [CGRM](https://github.com/Xue-Studios/CGRM), which calculates, checks the units and returns the number. The adapter does not calculate anything itself, so use it together with CGRM.

It is a LoRA adapter of 59.9 MB (`r=16`, `alpha=32`), trained on 2,000 questions in English.

## An example

| | |
| :--- | :--- |
| Question | A simple pendulum has length L = 88.5 +/- 0.3 cm under standard gravity g_0. Compute its period. |
| The model writes | `L = 88.5 ± 0.3 cm` and `2*pi*sqrt(L/g_0)`, as JSON between `<cgrm>` and `</cgrm>` |
| CGRM returns | 1.887518 ± 0.003199 s |

## What the test showed

The same 22 questions, with and without the adapter, on an AMD Radeon RX 7800 XT:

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

## Use it

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "XueStudios/CGRM-Sci-LoRA")
tokenizer = AutoTokenizer.from_pretrained("XueStudios/CGRM-Sci-LoRA")
```

The model expects the system message that it was trained with. `demo_local.py`, in the [repository](https://github.com/Xue-Studios/CGRM-Sci-LoRA), has it and runs the whole conversation with CGRM.

## Training

Three passes on an NVIDIA L4 with 4-bit QLoRA. Token accuracy counts pieces of text, not right answers.

| Pass | Training loss | Validation loss | Token accuracy |
| :---: | ---: | ---: | ---: |
| 1 | 0.2247 | 0.2237 | 91.45% |
| 2 | 0.1990 | 0.2098 | 91.86% |
| 3 | 0.1988 | 0.2084 | 91.93% |

## License

The adapter was trained on `Qwen/Qwen2.5-3B-Instruct` and works on top of it, so it is published under the same terms, the [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE):

- **You can** use it, change it and share it for research or evaluation.
- **For commercial use,** you need a license from Alibaba Cloud.
- **If you share it,** include the agreement (`LICENSE`) and the `NOTICE` file, and say what you changed.

This page said MIT before. The terms above are the ones that apply.

*Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.*

What Xue Studios changed: it trained this adapter. The Qwen weights are neither changed nor included here. The code and the data in the [repository](https://github.com/Xue-Studios/CGRM-Sci-LoRA) have their own license, Apache 2.0.

## Links

- [CGRM](https://github.com/Xue-Studios/CGRM), the calculator
- [Data, training and test](https://github.com/Xue-Studios/CGRM-Sci-LoRA)
- [Dataset](https://huggingface.co/datasets/XueStudios/CGRM-Sci-Dataset)
