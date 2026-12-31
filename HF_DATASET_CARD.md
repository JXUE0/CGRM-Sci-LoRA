---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- scientific-computing
- neuro-symbolic
- si-units
- codata
- cgrm
---

# CGRM-Sci-Dataset: science questions written as CGRM commands

2,200 questions in English, 2,000 for training and 200 for testing. Each one has the commands that answer it, the result that [CGRM](https://github.com/Xue-Studios/CGRM) calculated and a short final answer.

It trained [CGRM-Sci-LoRA](https://huggingface.co/XueStudios/CGRM-Sci-LoRA). The program that makes it is in the [repository](https://github.com/Xue-Studios/CGRM-Sci-LoRA).

## What it covers

| Kind | Questions |
| :--- | ---: |
| `pendulum_si_dual` | 345 |
| `iupac_gas_rms` | 295 |
| `iupac_stoichiometry` | 289 |
| `codata_photon` | 288 |
| `kinematics_dual_si` | 283 |
| `codata_gravity` | 190 |
| `dual_solver` | 118 |
| `quadrature_integrate` | 113 |
| `passive_conceptual`, with no calculation | 111 |
| `guardrail_dim_mismatch`, refused | 92 |
| `guardrail_physical_bound`, refused | 76 |

## Know before you use it

- **The questions come from templates.** The test part has the wording of the training part, with other numbers. A good result on it doesn't show how a model does with questions written by people.
- **13 test questions are also in the training part,** all of the kind with no calculation.
- **The results came from CGRM 1.2.0.** All 2,089 calculations gave the same result with the corrected engine of December 2026.

## License

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Copyright 2026 Xue Studios LLC. Copies downloaded before this change stay under the MIT License.
