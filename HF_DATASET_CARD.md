---
license: mit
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

# CGRM-Sci-Dataset

**2,200 CGRM-verified scientific instruction-tuning examples** (`2,000` train + `200` eval) generated and 100% verified against the deterministic `float64` + SI dimensional engine of [CGRM v1.2.0](https://github.com/JXUE0/CGRM).

Every `<cgrm>...</cgrm>` block is executed through CGRM to produce exact `<res>...</res>` ground truth across 11 categories:
- `pendulum_si_dual` (345), `iupac_gas_rms` (295), `iupac_stoichiometry` (289), `codata_photon` (288), `kinematics_dual_si` (283), `codata_gravity` (190), `dual_solver` (118), `quadrature_integrate` (113), `passive_conceptual` (111), `guardrail_dim_mismatch` (92), `guardrail_physical_bound` (76).
