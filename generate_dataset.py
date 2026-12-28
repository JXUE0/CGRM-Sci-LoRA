"""Generate a 100% CGRM-verified scientific instruction-tuning dataset for CGRM-Sci-LoRA.

Every <cgrm>...</cgrm> block is executed in-process through CGRM's real float64 + SI
dimensional engine so every <res>...</res> and final numeric answer is mathematically exact.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "CGRM scientific verifier backpack is active. For exact float64 math, SI unit validation, "
    "CODATA 2022 constants (c_0, h_planck, hbar, k_B, N_A, R_gas, e_charge, G_grav, g_0, pi), "
    "IUPAC molar_mass(Formula), Cl(0,0,1) error propagation, solve(expr,var,x0), integrate(expr,var,a,b), "
    "or u32 bitwise ops, emit a JSON array of commands inside <cgrm>...</cgrm> and stop. "
    "You will receive exact verified outputs in <res>...</res>; then write your concise final answer. "
    "For purely conceptual or non-computational questions, answer directly without <cgrm>."
)

GASES = ["H2", "He", "N2", "O2", "CO2", "CH4", "NH3", "Ar", "H2O", "Ne"]
COMPOUNDS = [
    "H2O", "CO2", "NaCl", "H2SO4", "Ca(OH)2", "C6H12O6", "KMnO4", "NH4NO3",
    "NaHCO3", "CH3COOH", "Fe2O3", "CaCO3", "MgSO4", "Al2(SO4)3", "C2H5OH",
]

PASSIVE_QA = [
    (
        "In two sentences, explain who William Kingdon Clifford was.",
        "William Kingdon Clifford (1845-1879) was an English mathematician and philosopher who generalized quaternions and Grassmann's exterior algebra into geometric algebra (Clifford algebras). His work unified inner and outer products into the geometric product and laid mathematical foundations later used in relativity and quantum mechanics.",
    ),
    (
        "What is the difference between precision and accuracy in experimental physics?",
        "Accuracy describes how close a measurement is to the true physical value, whereas precision describes how tightly repeated measurements cluster together. A systematic bias can produce high precision with poor accuracy.",
    ),
    (
        "Why is dimensional analysis useful before solving a physics equation?",
        "Dimensional analysis checks that both sides of an equation and every summed term share the same SI base dimensions [m, kg, s, A, K, mol, cd]. It catches algebra errors, unit mix-ups, and invalid transcendental arguments before numerical evaluation.",
    ),
    (
        "Briefly explain what a dual number is in automatic differentiation.",
        "A dual number has the form a + b*eps with eps^2 = 0, belonging to the degenerate Clifford algebra Cl(0,0,1). Evaluating a smooth function f(a + b*eps) yields f(a) + f'(a)*b*eps in a single forward pass with exact analytical derivatives.",
    ),
    (
        "What does the Second Law of Thermodynamics state about heat engines?",
        "No cyclic heat engine operating between a hot reservoir at T_h and a cold reservoir at T_c can exceed the Carnot efficiency 1 - T_c / T_h. Equivalently, the total entropy of an isolated system never decreases.",
    ),
    (
        "Explain the difference between an exothermic and an endothermic reaction.",
        "An exothermic reaction releases heat to its surroundings (negative enthalpy change, delta H < 0), whereas an endothermic reaction absorbs heat from its surroundings (positive enthalpy change, delta H > 0).",
    ),
    (
        "What is the role of Avogadro's constant in chemistry?",
        "Avogadro's constant N_A = 6.02214076e23 mol^-1 links the microscopic count of atoms or molecules to the macroscopic amount of substance in moles, connecting atomic masses to molar masses.",
    ),
    (
        "Why does catastrophic cancellation happen in floating-point arithmetic?",
        "Catastrophic cancellation occurs when subtracting two nearly equal large floating-point numbers, wiping out leading significant digits and amplifying relative rounding error. Performing exact float64 evaluation or algebraic reformulation avoids digit loss.",
    ),
]


def _run_cgrm(engine_cls: Any, model_cls: Any, cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eng = engine_cls(model_cls(dim=16))
    return [eng.execute_json(json.dumps(c)) for c in cmds]


def _fmt_num(x: float) -> str:
    return f"{x:.6g}" if abs(x) >= 1e4 or (abs(x) > 0 and abs(x) < 1e-3) else f"{x:.6f}".rstrip("0").rstrip(".")


def gen_pendulum(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    use_cm = rng.choice([True, False])
    if use_cm:
        L = round(rng.uniform(25.0, 350.0), 1)
        err = round(rng.uniform(0.1, 1.5), 2)
        unit = "cm"
    else:
        L = round(rng.uniform(0.25, 4.5), 3)
        err = round(rng.uniform(0.001, 0.02), 4)
        unit = "m"
    prompt = (
        f"A simple pendulum has length L = {L} +/- {err} {unit} under standard gravity g_0. "
        f"Compute its period T in SI seconds and exact RSS uncertainty."
    )
    cmds = [
        {"op": "assert", "s": "L", "r": "length", "o": L, "err": err, "unit": unit},
        {"op": "eval", "code": "2 * pi * sqrt(L / g_0)"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "s"
    v, e = res[-1]["value"], res[-1]["err_rss"]
    final = f"The verified pendulum period is T = {_fmt_num(v)} ± {_fmt_num(e)} s (SI)."
    return _pack_two_turn("pendulum_si_dual", prompt, cmds, res, final)


def gen_photon_energy(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    lam_nm = round(rng.uniform(120.0, 1550.0), 1)
    want_ev = rng.choice([True, False])
    if want_ev:
        prompt = f"Calculate the photon energy in Joules and electron-volts for wavelength lambda = {lam_nm} nm."
        cmds = [
            {"op": "assert", "s": "lam", "r": "wavelength", "o": lam_nm, "unit": "nm"},
            {"op": "eval", "code": "E_J = h_planck * c_0 / lam; E_J / e_charge"},
        ]
        res = _run_cgrm(engine_cls, model_cls, cmds)
        assert res[-1]["ok"]
        ej = res[-1]["bound_vars"]["E_J"]["value"]
        ev = res[-1]["value"]
        final = f"For lambda = {lam_nm} nm, the verified photon energy is E = {_fmt_num(ej)} J ({_fmt_num(ev)} eV)."
    else:
        prompt = f"Compute the exact SI photon energy (in Joules) for wavelength lambda = {lam_nm} nm using CODATA 2022 constants."
        cmds = [
            {"op": "assert", "s": "lam", "r": "wavelength", "o": lam_nm, "unit": "nm"},
            {"op": "eval", "code": "h_planck * c_0 / lam"},
        ]
        res = _run_cgrm(engine_cls, model_cls, cmds)
        assert res[-1]["ok"] and res[-1]["unit"] == "J"
        final = f"The verified photon energy is E = {_fmt_num(res[-1]['value'])} J."
    return _pack_two_turn("codata_photon", prompt, cmds, res, final)


def gen_gas_rms(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    gas = rng.choice(GASES)
    use_c = rng.choice([True, False])
    if use_c:
        temp = round(rng.uniform(-50.0, 250.0), 1)
        unit = "degC"
    else:
        temp = round(rng.uniform(100.0, 800.0), 1)
        unit = "K"
    prompt = f"Compute the RMS speed of {gas} gas at T = {temp} {unit} in SI units (m/s)."
    cmds = [
        {"op": "assert", "s": "T", "r": "temp", "o": temp, "unit": unit},
        {"op": "eval", "code": f"sqrt(3 * R_gas * T / molar_mass({gas}))"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "m/s"
    final = f"The verified RMS velocity of {gas} at {temp} {unit} is v_rms = {_fmt_num(res[-1]['value'])} m/s."
    return _pack_two_turn("iupac_gas_rms", prompt, cmds, res, final)


def gen_molar_mass(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    formula = rng.choice(COMPOUNDS)
    grams = round(rng.uniform(5.0, 250.0), 2)
    prompt = f"How many moles are in {grams} g of {formula}? Use exact IUPAC atomic weights."
    cmds = [
        {"op": "assert", "s": "mass_sample", "r": "mass", "o": grams, "unit": "g"},
        {"op": "eval", "code": f'mm = molar_mass("{formula}"); mass_sample / mm'},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "mol"
    m_val = res[-1]["bound_vars"]["mm"]["value"] * 1000.0
    final = f"The molar mass of {formula} is {_fmt_num(m_val)} g/mol, so {grams} g corresponds to {_fmt_num(res[-1]['value'])} mol."
    return _pack_two_turn("iupac_stoichiometry", prompt, cmds, res, final)


def gen_kinetic_energy(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    m = round(rng.uniform(0.5, 50.0), 2)
    dm = round(rng.uniform(0.01, 0.2), 3)
    v = round(rng.uniform(2.0, 45.0), 2)
    dv = round(rng.uniform(0.05, 0.5), 3)
    prompt = (
        f"An object of mass m = {m} +/- {dm} kg moves at v = {v} +/- {dv} m/s. "
        f"Compute its kinetic energy K = 0.5 * m * v^2 in Joules with exact RSS uncertainty."
    )
    cmds = [
        {"op": "assert", "s": "m", "r": "mass", "o": m, "err": dm, "unit": "kg"},
        {"op": "assert", "s": "v", "r": "vel", "o": v, "err": dv, "unit": "m/s"},
        {"op": "eval", "code": "0.5 * m * (v ** 2)"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "J"
    final = f"The verified kinetic energy is K = {_fmt_num(res[-1]['value'])} ± {_fmt_num(res[-1]['err_rss'])} J."
    return _pack_two_turn("kinematics_dual_si", prompt, cmds, res, final)


def gen_gravity_codata(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    m1 = round(rng.uniform(100.0, 5000.0), 1)
    m2 = round(rng.uniform(100.0, 5000.0), 1)
    dist = round(rng.uniform(1.0, 25.0), 2)
    prompt = (
        f"Compute the gravitational force in Newtons between m1 = {m1} kg and m2 = {m2} kg "
        f"separated by r = {dist} m, propagating CODATA 2022 uncertainty in G_grav."
    )
    cmds = [
        {"op": "assert", "s": "m1", "r": "mass", "o": m1, "unit": "kg"},
        {"op": "assert", "s": "m2", "r": "mass", "o": m2, "unit": "kg"},
        {"op": "assert", "s": "dist", "r": "len", "o": dist, "unit": "m"},
        {"op": "eval", "code": "G_grav * m1 * m2 / (dist ** 2)"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "N"
    final = f"The verified gravitational force is F = {_fmt_num(res[-1]['value'])} ± {_fmt_num(res[-1]['err_rss'])} N."
    return _pack_two_turn("codata_gravity", prompt, cmds, res, final)


def gen_kepler_or_integral(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    if rng.choice([True, False]):
        ecc = round(rng.uniform(0.05, 0.75), 3)
        mean_anom = round(rng.uniform(0.2, 2.8), 3)
        prompt = f"Solve Kepler's equation x - {ecc} * sin(x) - {mean_anom} = 0 for x starting at x0 = {mean_anom}."
        cmds = [{"op": "eval", "code": f"solve(x - {ecc} * sin(x) - {mean_anom}, x, {mean_anom})"}]
        res = _run_cgrm(engine_cls, model_cls, cmds)
        assert res[-1]["ok"]
        final = f"The verified Newton-Raphson root is x = {res[-1]['value']:.12f}."
        return _pack_two_turn("dual_solver", prompt, cmds, res, final)

    alpha = round(rng.uniform(0.5, 3.0), 2)
    b = round(rng.uniform(0.5, 2.5), 2)
    prompt = f"Compute the definite integral of exp(-({alpha} * x^2)) with respect to x from 0 to {b}."
    cmds = [{"op": "eval", "code": f"integrate(exp(-({alpha} * (x ** 2))), x, 0, {b})"}]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"]
    final = f"The verified Gauss-Legendre integral is {res[-1]['value']:.12f}."
    return _pack_two_turn("quadrature_integrate", prompt, cmds, res, final)


def gen_guardrail_negative(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    if rng.choice([True, False]):
        d = round(rng.uniform(1.0, 50.0), 1)
        t = round(rng.uniform(1.0, 20.0), 1)
        prompt = f"If d = {d} m and t = {t} s, compute d + t and check dimensional validity."
        cmds = [
            {"op": "assert", "s": "d", "r": "dist", "o": d, "unit": "m"},
            {"op": "assert", "s": "t", "r": "time", "o": t, "unit": "s"},
            {"op": "eval", "code": "d + t"},
        ]
        res = _run_cgrm(engine_cls, model_cls, cmds)
        assert not res[-1]["ok"] and res[-1]["code"] == "ERR_DIMENSION_MISMATCH"
        final = (
            f"CGRM rejected `d + t` with `ERR_DIMENSION_MISMATCH`: you cannot add length [m] and time [s]. "
            f"Only quantities with identical SI dimensions can be added."
        )
        return _pack_two_turn("guardrail_dim_mismatch", prompt, cmds, res, final)

    tc = round(rng.uniform(-450.0, -275.0), 1)
    prompt = f"Set gas temperature T = {tc} degC and check if it is physically valid."
    cmds = [{"op": "assert", "s": "T", "r": "temp", "o": tc, "unit": "degC"}]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert not res[-1]["ok"] and res[-1]["code"] == "ERR_PHYSICAL_BOUND"
    final = (
        f"CGRM rejected T = {tc} degC with `ERR_PHYSICAL_BOUND`: converting to Kelvin gives "
        f"{tc + 273.15:.2f} K, which violates absolute zero (T >= 0 K)."
    )
    return _pack_two_turn("guardrail_physical_bound", prompt, cmds, res, final)


def gen_passive(rng: random.Random) -> dict[str, Any]:
    q, a = rng.choice(PASSIVE_QA)
    return {
        "category": "passive_conceptual",
        "verified": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def _pack_two_turn(
    category: str,
    prompt: str,
    cmds: list[dict[str, Any]],
    res: list[dict[str, Any]],
    final_answer: str,
) -> dict[str, Any]:
    cgrm_turn = f"<cgrm>{json.dumps(cmds, separators=(',', ':'))}</cgrm>"
    res_turn = f"<res>{json.dumps(res, separators=(',', ':'))}</res>"
    return {
        "category": category,
        "verified": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": cgrm_turn},
            {"role": "user", "content": res_turn},
            {"role": "assistant", "content": final_answer},
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate CGRM-verified scientific dataset for LoRA fine-tuning.")
    ap.add_argument("--cgrm-repo", default="../CGRM", help="Path to CGRM repository containing src/cgrm")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    cgrm_src = (Path(args.cgrm_repo).resolve() / "src")
    if str(cgrm_src) not in sys.path:
        sys.path.insert(0, str(cgrm_src))
    from cgrm.engine import CGRMEngine
    from cgrm.model import CGRMCompleteModel

    rng = random.Random(args.seed)
    generators = [
        ("pendulum", 0.16, lambda: gen_pendulum(rng, CGRMEngine, CGRMCompleteModel)),
        ("photon", 0.14, lambda: gen_photon_energy(rng, CGRMEngine, CGRMCompleteModel)),
        ("gas_rms", 0.14, lambda: gen_gas_rms(rng, CGRMEngine, CGRMCompleteModel)),
        ("molar_mass", 0.12, lambda: gen_molar_mass(rng, CGRMEngine, CGRMCompleteModel)),
        ("kinematics", 0.12, lambda: gen_kinetic_energy(rng, CGRMEngine, CGRMCompleteModel)),
        ("gravity", 0.08, lambda: gen_gravity_codata(rng, CGRMEngine, CGRMCompleteModel)),
        ("solvers", 0.10, lambda: gen_kepler_or_integral(rng, CGRMEngine, CGRMCompleteModel)),
        ("guardrails", 0.08, lambda: gen_guardrail_negative(rng, CGRMEngine, CGRMCompleteModel)),
        ("passive", 0.06, lambda: gen_passive(rng)),
    ]
    weights = [w for _, w, _ in generators]

    total = args.n_train + args.n_eval
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for _ in range(total):
        _, _, fn = rng.choices(generators, weights=weights, k=1)[0]
        row = fn()
        rows.append(row)
        cat = row["category"]
        counts[cat] = counts.get(cat, 0) + 1

    rng.shuffle(rows)
    train_rows = rows[: args.n_train]
    eval_rows = rows[args.n_train :]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "eval.jsonl").open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "verified_rate": 1.0,
        "categories": dict(sorted(counts.items())),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
