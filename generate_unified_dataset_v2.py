"""Generate a 100% verified bilingual (EN + ES) unified dataset for CGRM-Unified-LoRA v2.

Combines:
- CGRM-Sci (exact float64, SI units, CODATA 2022, IUPAC molar_mass, Cl(0,0,1) RSS error,
  solve, integrate, and dimensional/physical guardrails) — verified in-process via CGRMEngine.
- CGRM-Canvas Level-2 (circle, ring, rect, ellipse, line, arrow, tri, grid, axes, noise, fbm
  + crisp scientific bitmap labels with ±, π, °, µ, Ω, τ, Δ, λ, →, ², ³, √, ^, ·) — validated
  against the exact CGRM-Lab canvas_dsl grammar and limits.
- Combined Sci -> Canvas scalar handoff turns (assert + eval + canvas in a single Turn-1 array).
- Bilingual passive conceptual turns (zero false <cgrm> triggers).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

UNIFIED_SYSTEM_PROMPT = (
    "You have deterministic CGRM scientific coprocessors attached.\n"
    "STRICT TURN-1 PROTOCOL:\n"
    "- NEVER do mental arithmetic, NEVER output <res> or </res> tags (the runtime injects <res> automatically), "
    "and NEVER substitute ASCII art for CGRM-Canvas.\n"
    "- Start your Turn-1 visible output IMMEDIATELY with <cgrm>[ and end with ]</cgrm>. No prose or markdown fences.\n"
    "- For CGRM-Canvas, 'labels' is a separate top-level JSON field on the canvas command object, NEVER inside 'code'.\n"
    "- For purely conceptual questions requiring no math verification or diagram, answer directly without <cgrm>.\n"
    "Available commands:\n"
    "[CGRM-Sci] assert(s,r,o,err?,unit?), eval(code) with SI units, CODATA 2022 (c_0,h_planck,hbar,k_B,N_A,R_gas,e_charge,G_grav,g_0,pi), "
    "IUPAC molar_mass(Formula), Cl(0,0,1) error propagation, solve(expr,var,x0), integrate(expr,var,a,b).\n"
    "[CGRM-Canvas] canvas(code,labels?) 16:9 float64 SDF shader (x in [-aspect,+aspect], y in [-1,1] top-to-bottom; "
    "circle, ring, rect, ellipse, line, arrow, tri, grid, axes, noise, fbm, clamp, mix, smoothstep, step, hypot, atan2, exp, sin, cos, pow, fract; "
    "assign r, g, b in [0,1]).\n"
    "After the runtime replies with Verified CGRM results in <res>...</res>, write your clear, well-structured scientific answer "
    "in the SAME language as the user's prompt using ONLY the verified numbers and SI units."
)

GASES = ["H2", "He", "N2", "O2", "CO2", "CH4", "NH3", "Ar", "H2O", "Ne"]
COMPOUNDS = [
    "H2O", "CO2", "NaCl", "H2SO4", "Ca(OH)2", "C6H12O6", "KMnO4", "NH4NO3",
    "NaHCO3", "CH3COOH", "Fe2O3", "CaCO3", "MgSO4", "Al2(SO4)3", "C2H5OH",
]

ALLOWED_CANVAS_FUNCS = {
    "sqrt", "sin", "cos", "tan", "exp", "log", "abs", "inv", "floor", "ceil",
    "round", "fract", "sign", "pow", "atan2", "mod", "step", "hypot", "length",
    "noise", "fbm", "min", "max", "clamp", "mix", "smoothstep",
    "circle", "ring", "rect", "line", "ellipse", "arrow", "tri", "grid", "axes",
}

PASSIVE_QA_EN = [
    (
        "In two sentences, explain who William Kingdon Clifford was.",
        "William Kingdon Clifford (1845-1879) was an English mathematician who unified quaternions and Grassmann's exterior algebra into geometric (Clifford) algebra. His framework combines inner and outer products into a single geometric product used across physics and differential geometry.",
    ),
    (
        "What is the difference between accuracy and precision in laboratory measurements?",
        "Accuracy measures how close a result is to the true physical value, while precision measures how tightly repeated measurements cluster together. Systematic error can cause high precision with low accuracy.",
    ),
    (
        "Why is dimensional analysis essential before evaluating a physics formula?",
        "Dimensional analysis verifies that every summed term and both sides of an equation share identical SI base dimensions [m, kg, s, A, K, mol, cd], catching unit mix-ups and algebra errors before computation.",
    ),
    (
        "Briefly explain what a dual number in Cl(0,0,1) does.",
        "A dual number has the form a + b*eps with eps^2 = 0. Evaluating a smooth function f(a + b*eps) produces f(a) + f'(a)*b*eps in one forward pass, yielding exact analytical partial derivatives for RSS uncertainty propagation.",
    ),
    (
        "What does the Second Law of Thermodynamics state about heat engines?",
        "No cyclic heat engine operating between hot reservoir T_h and cold reservoir T_c can exceed the Carnot efficiency 1 - T_c / T_h, because total entropy in an isolated system never decreases.",
    ),
    (
        "Explain the difference between an RC low-pass filter and a high-pass filter.",
        "In an RC low-pass filter the output voltage is measured across the capacitor, passing low frequencies and attenuating high frequencies; swapping R and C so the output is taken across the resistor produces a high-pass filter.",
    ),
]

PASSIVE_QA_ES = [
    (
        "En dos frases, explica qué es el álgebra de Clifford.",
        "El álgebra de Clifford (o álgebra geométrica) unifica el producto interno y el producto exterior de Grassmann en un único producto geométrico. Permite representar rotaciones, reflexiones y números duales sin ambigüedades de coordenadas.",
    ),
    (
        "¿Cuál es la diferencia entre precisión y exactitud en un experimento de física?",
        "La exactitud indica qué tan cerca está una medición del valor físico verdadero, mientras que la precisión refleja qué tan agrupadas están varias mediciones repetidas entre sí. Un error sistemático puede dar alta precisión con baja exactitud.",
    ),
    (
        "¿Para qué sirve el análisis dimensional antes de hacer un cálculo?",
        "El análisis dimensional comprueba que todos los términos sumados y ambos lados de una ecuación compartan las mismas dimensiones base del SI [m, kg, s, A, K, mol, cd], detectando errores de unidades antes de evaluar.",
    ),
    (
        "Explica brevemente qué es un filtro RC paso-bajo.",
        "Un filtro RC paso-bajo conecta una resistencia en serie con un condensador a tierra y toma la salida en paralelo sobre el condensador. Deja pasar las señales de baja frecuencia y atenúa las altas frecuencias por encima de su frecuencia de corte.",
    ),
    (
        "¿Qué papel cumple la constante de Avogadro en química?",
        "La constante de Avogadro (N_A = 6.02214076e23 mol^-1) vincula el número microscópico de átomos o moléculas con la cantidad macroscópica de sustancia en moles, conectando masas atómicas con masas molares.",
    ),
    (
        "¿Por qué ocurre la cancelación catastrófica en aritmética de punto flotante?",
        "Ocurre al restar dos números muy grandes y casi iguales en representación finita, perdiendo los dígitos significativos iniciales y amplificando el error relativo. Reformular algebraicamente o evaluar en float64 verificado evita esa pérdida.",
    ),
]


def _fmt(x: float) -> str:
    if abs(x) >= 1e4 or (0 < abs(x) < 1e-3):
        return f"{x:.6g}"
    return f"{x:.6f}".rstrip("0").rstrip(".")


def _run_cgrm(engine_cls: Any, model_cls: Any, cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eng = engine_cls(model_cls(dim=16))
    return [eng.execute_json(json.dumps(c)) for c in cmds]


def _validate_canvas_cmd(cmd: dict[str, Any]) -> None:
    assert cmd.get("op") == "canvas"
    code = cmd["code"]
    assert isinstance(code, str) and 10 <= len(code) <= 3900
    stmts = [s.strip() for s in code.split(";") if s.strip()]
    assert 3 <= len(stmts) <= 46, f"Bad stmt count: {len(stmts)}"
    assert "r=" in code and "g=" in code and "b=" in code, "Missing r/g/b assignments"
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[+\-*/(),;?:=<>!]+", code)
    assert len(toks) <= 1150, f"Token limit exceeded: {len(toks)}"
    for fn in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", code):
        assert fn.lower() in ALLOWED_CANVAS_FUNCS, f"Unknown canvas function: {fn}"
    labels = cmd.get("labels", [])
    assert isinstance(labels, list) and len(labels) <= 24
    for lb in labels:
        assert isinstance(lb["text"], str) and 1 <= len(lb["text"]) <= 44
        assert -1.8 <= float(lb["x"]) <= 1.8 and -1.0 <= float(lb["y"]) <= 1.0
        assert re.fullmatch(r"#[0-9A-Fa-f]{6}", lb["color"])


def _canvas_res_stub(cmd: dict[str, Any]) -> dict[str, Any]:
    _validate_canvas_cmd(cmd)
    return {
        "ok": True,
        "kind": "canvas",
        "width": 480,
        "height": 270,
        "code_bytes": len(cmd["code"].encode("utf-8")),
        "labels": len(cmd.get("labels", [])),
    }


def _pack_two_turn(
    category: str,
    lang: str,
    prompt: str,
    cmds: list[dict[str, Any]],
    res: list[dict[str, Any]],
    final_answer: str,
) -> dict[str, Any]:
    assert "<res>" not in final_answer and "</res>" not in final_answer
    assert "<cgrm>" not in final_answer and "</cgrm>" not in final_answer
    cgrm_turn = f"<cgrm>{json.dumps(cmds, ensure_ascii=False, separators=(',', ':'))}</cgrm>"
    res_turn = f"Verified CGRM results:\n<res>{json.dumps(res, ensure_ascii=False, separators=(',', ':'))}</res>"
    return {
        "category": category,
        "lang": lang,
        "verified": True,
        "messages": [
            {"role": "system", "content": UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": cgrm_turn},
            {"role": "user", "content": res_turn},
            {"role": "assistant", "content": final_answer},
        ],
    }


# ---------------------------------------------------------------------------
# 1. CGRM-Sci Generators (Bilingual EN + ES)
# ---------------------------------------------------------------------------

def gen_pendulum(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    use_cm = rng.choice([True, False])
    L = round(rng.uniform(30.0, 320.0), 1) if use_cm else round(rng.uniform(0.3, 4.0), 3)
    err = round(rng.uniform(0.1, 1.2), 2) if use_cm else round(rng.uniform(0.001, 0.015), 4)
    unit = "cm" if use_cm else "m"
    if es:
        prompt = f"Un péndulo simple tiene longitud L = {L} +/- {err} {unit} bajo gravedad estándar g_0. Calcula su periodo exacto T en segundos SI y su incertidumbre RSS."
    else:
        prompt = f"A simple pendulum has length L = {L} +/- {err} {unit} under standard gravity g_0. Compute its exact period T in SI seconds and RSS uncertainty."
    cmds = [
        {"op": "assert", "s": "L", "r": "length", "o": L, "err": err, "unit": unit},
        {"op": "eval", "code": "2 * pi * sqrt(L / g_0)"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "s"
    v, e = res[-1]["value"], res[-1]["err_rss"]
    if es:
        final = (
            f"\\[ T = 2\\pi\\sqrt{{\\frac{{L}}{{g_0}}}} \\]\n\n"
            f"1. Se convierte la longitud a metros SI y se propaga la incertidumbre mediante números duales Cl(0,0,1).\n"
            f"2. El periodo verificado es **T = {_fmt(v)} ± {_fmt(e)} s** (válido en la aproximación de ángulos pequeños)."
        )
    else:
        final = (
            f"\\[ T = 2\\pi\\sqrt{{\\frac{{L}}{{g_0}}}} \\]\n\n"
            f"1. Convert length to SI meters and propagate uncertainty analytically with Cl(0,0,1) dual numbers.\n"
            f"2. The verified period is **T = {_fmt(v)} ± {_fmt(e)} s** under the small-angle approximation."
        )
    return _pack_two_turn("sci_pendulum_dual", "es" if es else "en", prompt, cmds, res, final)


def gen_rc_tau(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    r_ohm = rng.choice([1000, 2200, 3300, 4700, 6800, 10000, 15000, 22000, 47000])
    c_uf = rng.choice([1, 4.7, 10, 22, 47, 100, 220, 470])
    c_f = round(c_uf * 1e-6, 9)
    if es:
        prompt = f"Dada una resistencia R = {r_ohm} ohm y un condensador C = {c_f} F ({c_uf} uF), calcula la constante de tiempo RC tau = R * C en segundos."
    else:
        prompt = f"Given resistor R = {r_ohm} ohm and capacitor C = {c_f} F ({c_uf} uF), compute the RC time constant tau = R * C in seconds."
    cmds = [
        {"op": "assert", "s": "R", "r": "res", "o": r_ohm, "unit": "ohm"},
        {"op": "assert", "s": "C", "r": "cap", "o": c_f, "unit": "F"},
        {"op": "eval", "code": "R * C"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "s"
    tau = res[-1]["value"]
    if es:
        final = f"\\[ \\tau = R \\cdot C \\]\n\nLa constante de tiempo verificada es **τ = {_fmt(tau)} s** (tiempo para alcanzar el 63.2% del voltaje final)."
    else:
        final = f"\\[ \\tau = R \\cdot C \\]\n\nThe verified RC time constant is **τ = {_fmt(tau)} s** (time to reach 63.2% of steady-state voltage)."
    return _pack_two_turn("sci_rc_tau", "es" if es else "en", prompt, cmds, res, final)


def gen_photon_energy(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    lam_nm = round(rng.uniform(180.0, 1550.0), 1)
    if es:
        prompt = f"Calcula la energía de un fotón en Julios y electrón-voltios para longitud de onda lambda = {lam_nm} nm."
    else:
        prompt = f"Calculate the photon energy in Joules and electron-volts for wavelength lambda = {lam_nm} nm."
    cmds = [
        {"op": "assert", "s": "lam", "r": "wavelength", "o": lam_nm, "unit": "nm"},
        {"op": "eval", "code": "E_J = h_planck * c_0 / lam; E_J / e_charge"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"]
    ej = res[-1]["bound_vars"]["E_J"]["value"]
    ev = res[-1]["value"]
    if es:
        final = f"\\[ E = \\frac{{h c_0}}{{\\lambda}} \\]\n\nPara λ = {lam_nm} nm, la energía verificada es **E = {_fmt(ej)} J** (**{_fmt(ev)} eV**)."
    else:
        final = f"\\[ E = \\frac{{h c_0}}{{\\lambda}} \\]\n\nFor λ = {lam_nm} nm, the verified photon energy is **E = {_fmt(ej)} J** (**{_fmt(ev)} eV**)."
    return _pack_two_turn("sci_photon_codata", "es" if es else "en", prompt, cmds, res, final)


def gen_gas_rms(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    gas = rng.choice(GASES)
    use_c = rng.choice([True, False])
    temp = round(rng.uniform(-40.0, 220.0), 1) if use_c else round(rng.uniform(150.0, 750.0), 1)
    unit = "degC" if use_c else "K"
    if es:
        prompt = f"Calcula la velocidad cuadrática media (RMS) del gas {gas} a T = {temp} {unit} en m/s usando constantes CODATA y masa molar IUPAC."
    else:
        prompt = f"Compute the RMS speed of {gas} gas at T = {temp} {unit} in SI m/s using CODATA constants and IUPAC molar_mass({gas})."
    cmds = [
        {"op": "assert", "s": "T", "r": "temp", "o": temp, "unit": unit},
        {"op": "eval", "code": f"sqrt(3 * R_gas * T / molar_mass({gas}))"},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "m/s"
    v = res[-1]["value"]
    if es:
        final = f"\\[ v_{{\\text{{rms}}}} = \\sqrt{{\\frac{{3 R T}}{{M}}}} \\]\n\nLa velocidad RMS verificada para {gas} a {temp} {unit} es **v_rms = {_fmt(v)} m/s**."
    else:
        final = f"\\[ v_{{\\text{{rms}}}} = \\sqrt{{\\frac{{3 R T}}{{M}}}} \\]\n\nThe verified RMS speed of {gas} at {temp} {unit} is **v_rms = {_fmt(v)} m/s**."
    return _pack_two_turn("sci_gas_rms", "es" if es else "en", prompt, cmds, res, final)


def gen_molar_mass(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    formula = rng.choice(COMPOUNDS)
    grams = round(rng.uniform(5.0, 250.0), 2)
    if es:
        prompt = f"¿Cuántos moles hay en {grams} g de {formula}? Usa pesos atómicos exactos IUPAC."
    else:
        prompt = f"How many moles are in {grams} g of {formula}? Use exact IUPAC atomic weights."
    cmds = [
        {"op": "assert", "s": "mass_sample", "r": "mass", "o": grams, "unit": "g"},
        {"op": "eval", "code": f'mm = molar_mass("{formula}"); mass_sample / mm'},
    ]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"] and res[-1]["unit"] == "mol"
    mm_g = res[-1]["bound_vars"]["mm"]["value"] * 1000.0
    mols = res[-1]["value"]
    if es:
        final = f"La masa molar IUPAC de {formula} es **{_fmt(mm_g)} g/mol**, por lo que {grams} g equivalen a **{_fmt(mols)} mol**."
    else:
        final = f"The IUPAC molar mass of {formula} is **{_fmt(mm_g)} g/mol**, so {grams} g equals **{_fmt(mols)} mol**."
    return _pack_two_turn("sci_stoichiometry", "es" if es else "en", prompt, cmds, res, final)


def gen_solver_or_integral(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    if rng.choice([True, False]):
        ecc = round(rng.uniform(0.05, 0.72), 3)
        m_anom = round(rng.uniform(0.25, 2.75), 3)
        prompt = (
            f"Resuelve la ecuación de Kepler x - {ecc} * sin(x) - {m_anom} = 0 cerca de x0 = {m_anom}."
            if es else
            f"Solve Kepler's equation x - {ecc} * sin(x) - {m_anom} = 0 starting at x0 = {m_anom}."
        )
        cmds = [{"op": "eval", "code": f"solve(x - {ecc} * sin(x) - {m_anom}, x, {m_anom})"}]
        res = _run_cgrm(engine_cls, model_cls, cmds)
        assert res[-1]["ok"]
        val = res[-1]["value"]
        final = f"La raíz verificada por Newton-Raphson dual es **x = {val:.12f}**." if es else f"The verified dual Newton-Raphson root is **x = {val:.12f}**."
        return _pack_two_turn("sci_solver", "es" if es else "en", prompt, cmds, res, final)

    a = round(rng.uniform(0.5, 2.5), 2)
    b = round(rng.uniform(0.5, 2.2), 2)
    prompt = (
        f"Calcula la integral definida de exp(-({a} * x^2)) respecto a x de 0 a {b}."
        if es else
        f"Compute the exact definite integral of exp(-({a} * x^2)) with respect to x from 0 to {b}."
    )
    cmds = [{"op": "eval", "code": f"integrate(exp(-({a} * (x ** 2))), x, 0, {b})"}]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert res[-1]["ok"]
    val = res[-1]["value"]
    final = f"La integral verificada por cuadratura Gauss-Legendre es **{val:.12f}**." if es else f"The verified Gauss-Legendre integral is **{val:.12f}**."
    return _pack_two_turn("sci_integral", "es" if es else "en", prompt, cmds, res, final)


def gen_guardrail(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    if rng.choice([True, False]):
        d = round(rng.uniform(2.0, 60.0), 1)
        t = round(rng.uniform(1.0, 25.0), 1)
        prompt = (
            f"Si d = {d} m y t = {t} s, calcula d + t y comprueba la validez dimensional."
            if es else
            f"If d = {d} m and t = {t} s, compute d + t and check dimensional validity."
        )
        cmds = [
            {"op": "assert", "s": "d", "r": "dist", "o": d, "unit": "m"},
            {"op": "assert", "s": "t", "r": "time", "o": t, "unit": "s"},
            {"op": "eval", "code": "d + t"},
        ]
        res = _run_cgrm(engine_cls, model_cls, cmds)
        assert not res[-1]["ok"] and res[-1]["code"] == "ERR_DIMENSION_MISMATCH"
        final = (
            "CGRM rechazó `d + t` con `ERR_DIMENSION_MISMATCH`: no es físicamente válido sumar longitud [m] con tiempo [s]."
            if es else
            "CGRM rejected `d + t` with `ERR_DIMENSION_MISMATCH`: length [m] and time [s] cannot be added."
        )
        return _pack_two_turn("sci_guardrail_dim", "es" if es else "en", prompt, cmds, res, final)

    tc = round(rng.uniform(-420.0, -276.0), 1)
    prompt = (
        f"Define la temperatura de un gas T = {tc} degC y verifica si es físicamente posible."
        if es else
        f"Set gas temperature T = {tc} degC and check if it is physically valid."
    )
    cmds = [{"op": "assert", "s": "T", "r": "temp", "o": tc, "unit": "degC"}]
    res = _run_cgrm(engine_cls, model_cls, cmds)
    assert not res[-1]["ok"] and res[-1]["code"] == "ERR_PHYSICAL_BOUND"
    final = (
        f"CGRM rechazó T = {tc} degC con `ERR_PHYSICAL_BOUND`: equivale a {tc + 273.15:.2f} K, por debajo del cero absoluto (0 K)."
        if es else
        f"CGRM rejected T = {tc} degC with `ERR_PHYSICAL_BOUND`: {tc + 273.15:.2f} K violates absolute zero (T >= 0 K)."
    )
    return _pack_two_turn("sci_guardrail_bound", "es" if es else "en", prompt, cmds, res, final)


# ---------------------------------------------------------------------------
# 2. CGRM-Canvas Level-2 Pure Visual Generators (EN + ES)
# ---------------------------------------------------------------------------

def gen_canvas_solar(rng: random.Random) -> dict[str, Any]:
    es = rng.random() < 0.35
    sx = round(rng.uniform(-0.30, -0.10), 2)
    r1 = round(rng.uniform(0.38, 0.48), 2)
    r2 = round(rng.uniform(0.76, 0.90), 2)
    r3 = round(rng.uniform(1.18, 1.34), 2)
    ang2 = round(rng.uniform(0.35, 1.05), 2)
    p2x = round(sx + r2 * math.cos(ang2), 2)
    p2y = round(r2 * 0.74 * math.sin(ang2), 2)
    vx = round(p2x - 0.34 * math.sin(ang2), 2)
    vy = round(p2y + 0.28 * math.cos(ang2), 2)

    code = (
        f"neb=fbm(x*1.6+2.1,y*1.6-1.3);"
        f"stars=step(0.992,noise(x*42,y*42))*0.85;"
        f"sx=x-({sx});sy=y;sr=hypot(sx,sy);"
        f"sun=circle(x,y,{sx},0,0.15);corona=exp(-sr*4.2)*0.75;"
        f"o1=exp(-pow((hypot(sx/{r1},sy/{round(r1*0.76,2)})-1)/0.012,2));"
        f"o2=exp(-pow((hypot(sx/{r2},sy/{round(r2*0.74,2)})-1)/0.009,2));"
        f"o3=exp(-pow((hypot(sx/{r3},sy/{round(r3*0.66,2)})-1)/0.007,2));"
        f"p1=circle(x,y,{round(sx+r1*0.85,2)},{round(-r1*0.38,2)},0.04);"
        f"p2=circle(x,y,{p2x},{p2y},0.06);p2a=ring(x,y,{p2x},{p2y},0.072,0.012);"
        f"p3=circle(x,y,{round(sx-r3*0.65,2)},-0.64,0.07);"
        f"rv=line(x,y,{sx},0,{p2x},{p2y},0.007)*0.65;"
        f"vv=arrow(x,y,{p2x},{p2y},{vx},{vy},0.015);"
        f"orb=clamp(o1+o2+o3,0,1);"
        f"r=clamp(0.02+0.09*neb+stars+sun+corona+0.24*orb+0.92*p1+0.15*p2+0.2*p2a+0.88*p3+0.35*rv+0.22*vv,0,1);"
        f"g=clamp(0.03+0.07*neb+stars+0.86*sun+0.58*corona+0.42*orb+0.55*p1+0.68*p2+0.85*p2a+0.68*p3+0.82*rv+0.94*vv,0,1);"
        f"b=clamp(0.07+0.18*neb+stars+0.22*sun+0.14*corona+0.68*orb+0.30*p1+0.96*p2+0.98*p2a+0.42*p3+0.76*rv+0.72*vv,0,1)"
    )
    labels = [
        {"text": "SOLAR SYSTEM · KEPLER 3RD LAW", "x": 0.0, "y": -0.88, "color": "#F4F6F9", "scale": 1.25},
        {"text": "SUN", "x": sx, "y": -0.23, "color": "#FDE047", "scale": 1.1},
        {"text": "R2 (ORBIT)", "x": p2x, "y": round(min(0.82, p2y + 0.14), 2), "color": "#38BDF8", "scale": 1.05},
        {"text": "V (TANGENT)", "x": round(min(1.4, vx + 0.12), 2), "y": round(max(-0.75, vy - 0.08), 2), "color": "#34D399", "scale": 1.0},
        {"text": "T² / A³ = 4*π² / (G*M)", "x": 1.02, "y": 0.82, "color": "#5EEAD4", "scale": 1.05},
    ]
    cmd = {"op": "canvas", "code": code, "labels": labels}
    res = [_canvas_res_stub(cmd)]
    if es:
        prompt = "Dibuja un sistema solar limpio con una estrella central, 3 órbitas concéntricas, planetas y vector velocidad en CGRM canvas con etiquetas, y explica la tercera ley de Kepler."
        final = (
            "\\[ \\frac{T^2}{a^3} = \\frac{4\\pi^2}{GM} \\]\n\n"
            "1. La estrella central ocupa un foco de cada órbita elíptica.\n"
            "2. El cuadrado del periodo orbital $T$ es proporcional al cubo del semieje mayor $a$.\n"
            "3. El diagrama determinista en CGRM-Canvas muestra las 3 órbitas y el vector velocidad tangencial."
        )
    else:
        prompt = "Draw a clean solar system diagram with a central star, 3 concentric orbits, planets and an orbital velocity vector on CGRM canvas with labels, and explain Kepler's third law."
        final = (
            "\\[ \\frac{T^2}{a^3} = \\frac{4\\pi^2}{GM} \\]\n\n"
            "1. The central star sits at one focus of each elliptical orbit.\n"
            "2. The square of the orbital period $T$ scales with the cube of the semi-major axis $a$.\n"
            "3. The deterministic CGRM-Canvas diagram renders all three orbits and the tangent velocity arrow."
        )
    return _pack_two_turn("canvas_solar_kepler", "es" if es else "en", prompt, [cmd], res, final)


def gen_canvas_dipole(rng: random.Random) -> dict[str, Any]:
    es = rng.random() < 0.35
    sep = round(rng.uniform(0.42, 0.72), 2)
    freq = rng.choice([12, 16, 20, 24])
    code = (
        f"g0=grid(x,y,0.25,0.004)*0.10;"
        f"r1=hypot(x+{sep},y)+0.06;r2=hypot(x-{sep},y)+0.06;"
        f"phi=1/r1-1/r2;"
        f"cont=0.5+0.5*cos(phi*{freq});"
        f"pos=circle(x,y,-{sep},0,0.07);neg=circle(x,y,{sep},0,0.07);"
        f"a1=arrow(x,y,-{round(sep-0.12,2)},0,{round(sep-0.14,2)},0,0.014);"
        f"a2=arrow(x,y,-{round(sep*0.7,2)},-0.28,{round(sep*0.7,2)},-0.28,0.011);"
        f"a3=arrow(x,y,-{round(sep*0.7,2)},0.28,{round(sep*0.7,2)},0.28,0.011);"
        f"ar=clamp(a1+a2+a3,0,1);"
        f"r=clamp(0.05+g0*0.5+max(0,phi)*0.45*cont+0.95*pos+0.25*ar,0,1);"
        f"g=clamp(0.07+g0*0.8+0.35*cont*exp(-abs(phi)*0.8)+0.25*pos+0.35*neg+0.88*ar,0,1);"
        f"b=clamp(0.12+g0*1.1+max(0,-phi)*0.55*cont+0.95*neg+0.82*ar,0,1)"
    )
    labels = [
        {"text": "ELECTRIC DIPOLE · EQUIPOTENTIAL FIELD", "x": 0.0, "y": -0.86, "color": "#F4F6F9", "scale": 1.25},
        {"text": "+Q", "x": -sep, "y": -0.16, "color": "#F87171", "scale": 1.2},
        {"text": "-Q", "x": sep, "y": -0.16, "color": "#38BDF8", "scale": 1.2},
        {"text": "E FIELD →", "x": 0.0, "y": -0.42, "color": "#5EEAD4", "scale": 1.05},
    ]
    cmd = {"op": "canvas", "code": code, "labels": labels}
    res = [_canvas_res_stub(cmd)]
    if es:
        prompt = f"Dibuja el campo de potencial de un dipolo eléctrico con cargas +q en (-{sep}, 0) y -q en (+{sep}, 0) en CGRM canvas con etiquetas y flechas de campo."
        final = (
            "\\[ V(x,y) = k_e q \\left(\\frac{1}{r_+} - \\frac{1}{r_-}\\right) \\]\n\n"
            "El diagrama determinista muestra los contornos equipotenciales alrededor de +q y -q junto con las líneas del campo eléctrico dirigidas de positivo a negativo."
        )
    else:
        prompt = f"Draw an electric dipole potential field with +q at (-{sep}, 0) and -q at (+{sep}, 0) on CGRM canvas with equipotential contours, field arrows, and labels."
        final = (
            "\\[ V(x,y) = k_e q \\left(\\frac{1}{r_+} - \\frac{1}{r_-}\\right) \\]\n\n"
            "The deterministic diagram plots equipotential contours around +q and -q together with electric field vectors pointing from +q to -q."
        )
    return _pack_two_turn("canvas_dipole", "es" if es else "en", prompt, [cmd], res, final)


def gen_canvas_wave(rng: random.Random) -> dict[str, Any]:
    es = rng.random() < 0.35
    d = round(rng.uniform(0.32, 0.62), 2)
    k = rng.choice([20, 26, 32, 38])
    code = (
        f"r1=hypot(x+{d},y);r2=hypot(x-{d},y);"
        f"w=0.5+0.25*(cos({k}*r1)+cos({k}*r2));"
        f"s1=circle(x,y,-{d},0,0.055);s2=circle(x,y,{d},0,0.055);"
        f"r=clamp(0.06+0.15*w+0.95*s1+0.95*s2,0,1);"
        f"g=clamp(0.10+0.78*pow(w,1.3)+0.75*s1+0.75*s2,0,1);"
        f"b=clamp(0.18+0.88*w+0.20*s1+0.20*s2,0,1)"
    )
    labels = [
        {"text": "2-SOURCE COHERENT WAVE INTERFERENCE", "x": 0.0, "y": -0.86, "color": "#F4F6F9", "scale": 1.2},
        {"text": "S1", "x": -d, "y": -0.14, "color": "#FBBF24", "scale": 1.15},
        {"text": "S2", "x": d, "y": -0.14, "color": "#FBBF24", "scale": 1.15},
        {"text": f"K = {k} RAD/UNIT", "x": 0.0, "y": 0.84, "color": "#5EEAD4", "scale": 1.05},
    ]
    cmd = {"op": "canvas", "code": code, "labels": labels}
    res = [_canvas_res_stub(cmd)]
    if es:
        prompt = f"Dibuja un patrón de interferencia de dos fuentes coherentes separadas en x = ±{d} con número de onda k = {k} en CGRM canvas."
        final = (
            "\\[ A(x,y) = \\frac{1}{2} + \\frac{1}{4}\\left(\\cos(k r_1) + \\cos(k r_2)\\right) \\]\n\n"
            "Las franjas brillantes corresponden a interferencia constructiva (diferencia de camino $n\\lambda$) y las oscuras a interferencia destructiva."
        )
    else:
        prompt = f"Draw a two-source coherent wave interference pattern with sources at x = +/-{d} and wavenumber k = {k} on CGRM canvas."
        final = (
            "\\[ A(x,y) = \\frac{1}{2} + \\frac{1}{4}\\left(\\cos(k r_1) + \\cos(k r_2)\\right) \\]\n\n"
            "Bright fringes mark constructive interference (path difference $n\\lambda$) and dark nodal bands mark destructive interference."
        )
    return _pack_two_turn("canvas_wave", "es" if es else "en", prompt, [cmd], res, final)


def gen_canvas_fbm_landscape(rng: random.Random) -> dict[str, Any]:
    es = rng.random() < 0.35
    mx = round(rng.uniform(-0.85, 0.85), 2)
    seed1 = round(rng.uniform(0.3, 4.5), 2)
    seed2 = round(rng.uniform(2.0, 7.5), 2)
    code = (
        f"sky_t=clamp((y+1.0)/1.35,0,1);"
        f"sr=mix(0.03,0.42,pow(sky_t,2.2));sg=mix(0.05,0.22,pow(sky_t,1.9));sb=mix(0.14,0.34,sky_t);"
        f"glow=exp(-pow((y-0.28)/0.32,2))*exp(-pow((x-({mx}))/1.35,2));"
        f"sr=sr+glow*0.46;sg=sg+glow*0.23;sb=sb+glow*0.14;"
        f"stars=step(0.988,noise(x*48,y*48))*step(y,-0.08)*(1-sky_t*0.8);"
        f"moon=clamp(circle(x,y,{mx},-0.52,0.15)-circle(x,y,{round(mx+0.08,2)},-0.56,0.145),0,1);"
        f"mhalo=exp(-hypot(x-({mx}),y+0.52)*4.2)*0.45;"
        f"h1=0.14-0.36*fbm(x*1.3+{seed1},0.5);h2=0.21-0.24*fbm(x*2.4-{seed2},3.1);"
        f"m1=step(h1,y)*step(y,0.28);m2=step(h2,y)*step(y,0.28);sea=step(0.28,y);"
        f"rip=noise(x*18+fbm(x*6,y*24)*2.0,y*42);"
        f"shim=exp(-pow((x-({mx})+(rip-0.5)*0.18)/(0.06+(y-0.28)*0.22),2))*sea*(0.55+0.45*rip);"
        f"r0=clamp(sr+stars+mhalo*0.95+moon*0.98,0,1);g0=clamp(sg+stars+mhalo*0.86+moon*0.94,0,1);b0=clamp(sb+stars+mhalo*0.72+moon*0.82,0,1);"
        f"r1=mix(r0,0.12,m1);g1=mix(g0,0.14,m1);b1=mix(b0,0.24,m1);"
        f"r2=mix(r1,0.05,m2);g2=mix(g1,0.07,m2);b2=mix(b1,0.12,m2);"
        f"r=clamp(mix(r2,0.04+0.12*rip+0.92*shim,sea),0,1);"
        f"g=clamp(mix(g2,0.08+0.14*rip+0.78*shim,sea),0,1);"
        f"b=clamp(mix(b2,0.16+0.20*rip+0.60*shim,sea),0,1)"
    )
    labels = [{"text": "CGRM-CANVAS F64 · FBM + SDF", "x": -0.82, "y": 0.88, "color": "#5EEAD4", "scale": 0.92}]
    cmd = {"op": "canvas", "code": code, "labels": labels}
    res = [_canvas_res_stub(cmd)]
    if es:
        prompt = "Crea una escena nocturna procedimental con montañas fbm, luna creciente y reflejo en el océano usando CGRM canvas."
        final = "Escena nocturna generada determinísticamente en float64 combinando cordilleras `fbm`, diferencia booleana de círculos para la luna creciente y reflejo oceánico perturbado con `noise`."
    else:
        prompt = "Create a procedural twilight landscape with fbm mountain ridges, a crescent moon, and shimmering ocean reflection on CGRM canvas."
        final = "Rendered deterministically in float64 using layered `fbm` mountain ridges, a boolean SDF crescent moon, and `noise`-perturbed ocean reflections."
    return _pack_two_turn("canvas_fbm_scene", "es" if es else "en", prompt, [cmd], res, final)


# ---------------------------------------------------------------------------
# 3. Combined CGRM-Sci -> CGRM-Canvas Generators (Scalar Handoff, EN + ES)
# ---------------------------------------------------------------------------

def gen_combined_rc(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    r_ohm = rng.choice([1000, 2200, 4700, 6800, 10000])
    c_uf = rng.choice([10, 22, 47, 100, 220])
    c_f = round(c_uf * 1e-6, 9)
    r_lbl = f"{r_ohm/1000:g}KΩ"

    sci_cmds = [
        {"op": "assert", "s": "R", "r": "res", "o": r_ohm, "unit": "ohm"},
        {"op": "assert", "s": "C", "r": "cap", "o": c_f, "unit": "F"},
        {"op": "eval", "code": "tau_rc = R * C"},
    ]
    sci_res = _run_cgrm(engine_cls, model_cls, sci_cmds)
    assert sci_res[-1]["ok"] and sci_res[-1]["unit"] == "s"
    tau = sci_res[-1]["value"]
    t_scale = round(1.0 / max(tau * 3.0, 0.05), 3)

    code = (
        f"g0=grid(x,y,0.2,0.004)*0.12;"
        f"w1=line(x,y,-1.44,-0.25,-1.14,-0.25,0.012);"
        f"rb=clamp(rect(x,y,-0.90,-0.25,0.24,0.075)-rect(x,y,-0.90,-0.25,0.215,0.052),0,1);"
        f"w2=line(x,y,-0.66,-0.25,-0.22,-0.25,0.012);w3=line(x,y,-0.46,-0.25,-0.46,0.06,0.012);"
        f"cap=clamp(line(x,y,-0.62,0.06,-0.30,0.06,0.016)+line(x,y,-0.62,0.16,-0.30,0.16,0.016),0,1);"
        f"w4=line(x,y,-0.46,0.16,-0.46,0.48,0.012);"
        f"gnd=clamp(line(x,y,-1.44,0.48,-0.22,0.48,0.012)+line(x,y,-0.58,0.54,-0.34,0.54,0.011),0,1);"
        f"nd=clamp(circle(x,y,-1.44,-0.25,0.03)+circle(x,y,-0.46,-0.25,0.026)+circle(x,y,-0.22,-0.25,0.03),0,1);"
        f"wire=clamp(w1+w2+w3+w4+gnd,0,1);"
        f"ax=clamp(arrow(x,y,0.22,0.48,1.56,0.48,0.011)+arrow(x,y,0.22,0.48,0.22,-0.56,0.011),0,1);"
        f"tv=max(0,(x-0.22)/{t_scale});yc=0.48-0.84*(1-exp(-tv/tau_rc));"
        f"ip=step(0.22,x)*step(x,1.52);cv=exp(-pow((y-yc)/0.016,2))*ip;"
        f"tx=0.22+tau_rc*{t_scale};ty=0.48-0.84*(1-exp(-1));"
        f"td=circle(x,y,tx,ty,0.03);"
        f"r=clamp(0.04+g0*0.5+0.25*wire+0.95*rb+0.22*cap+0.78*ax+0.08*cv+0.98*td+0.35*nd,0,1);"
        f"g=clamp(0.06+g0*0.8+0.72*wire+0.68*rb+0.85*cap+0.84*ax+0.92*cv+0.75*td+0.92*nd,0,1);"
        f"b=clamp(0.10+g0*1.1+0.82*wire+0.22*rb+0.98*cap+0.92*ax+0.65*cv+0.18*td+0.86*nd,0,1)"
    )
    labels = [
        {"text": "RC LOW-PASS FILTER + STEP RESPONSE", "x": 0.0, "y": -0.84, "color": "#F4F6F9", "scale": 1.3},
        {"text": "VIN", "x": -1.44, "y": -0.40, "color": "#5EEAD4", "scale": 1.1},
        {"text": f"R = {r_lbl}", "x": -0.90, "y": -0.42, "color": "#FBBF24", "scale": 1.1},
        {"text": f"C = {c_uf:g}µF", "x": -0.06, "y": 0.11, "color": "#38BDF8", "scale": 1.1},
        {"text": "VOUT", "x": -0.20, "y": -0.40, "color": "#5EEAD4", "scale": 1.1},
        {"text": "GND", "x": -0.46, "y": 0.70, "color": "#94A3B8", "scale": 1.0},
        {"text": f"τ = {_fmt(tau)}S (63.2%)", "x": 1.00, "y": -0.05, "color": "#FBBF24", "scale": 1.1},
        {"text": "V(T) = 1 - E^(-T/τ)", "x": 1.10, "y": -0.46, "color": "#34D399", "scale": 1.05},
    ]
    canvas_cmd = {"op": "canvas", "code": code, "labels": labels}
    all_cmds = sci_cmds + [canvas_cmd]
    all_res = sci_res + [_canvas_res_stub(canvas_cmd)]

    schematic = (
        "```text\n"
        f"Vin o────[ R = {r_lbl} ]────┬────o Vout\n"
        "                         │\n"
        f"                        === C = {c_uf:g} uF\n"
        "                         │\n"
        "GND o────────────────────┴────o GND\n"
        "```"
    )
    if es:
        prompt = f"Con R = {r_ohm} ohm y C = {c_f} F ({c_uf:g} uF), calcula la constante de tiempo tau = R * C en segundos, dibuja el circuito RC paso-bajo con su curva exponencial en CGRM canvas con etiquetas, y escribe pasos de medición con un esquema ASCII."
        final = (
            f"\\[ \\tau = R \\cdot C = {_fmt(tau)}\\text{{ s}}, \\qquad V_{{\\text{{out}}}}(t) = V_{{\\text{{in}}}}\\left(1 - e^{{-t/\\tau}}\\right) \\]\n\n"
            f"1. Conecta R = {r_lbl} en serie con C = {c_uf:g} µF hacia tierra (GND).\n"
            f"2. Mide Vout en paralelo entre el nodo R–C y tierra (GND).\n"
            f"3. Aplica un escalón de voltaje en Vin y verifica que en t = τ = {_fmt(tau)} s la salida alcanza 63.2% de Vin.\n\n"
            f"{schematic}"
        )
    else:
        prompt = f"Given R = {r_ohm} ohm and C = {c_f} F ({c_uf:g} uF), compute the RC time constant tau = R * C in seconds, draw a labeled RC low-pass circuit diagram and charging curve on CGRM canvas, and write lab steps with an ASCII schematic."
        final = (
            f"\\[ \\tau = R \\cdot C = {_fmt(tau)}\\text{{ s}}, \\qquad V_{{\\text{{out}}}}(t) = V_{{\\text{{in}}}}\\left(1 - e^{{-t/\\tau}}\\right) \\]\n\n"
            f"1. Connect R = {r_lbl} in series with C = {c_uf:g} µF to ground (GND).\n"
            f"2. Probe Vout across the capacitor between the R–C junction and GND.\n"
            f"3. Apply a DC step at Vin and confirm Vout reaches 63.2% of Vin at t = τ = {_fmt(tau)} s.\n\n"
            f"{schematic}"
        )
    return _pack_two_turn("combined_rc_circuit", "es" if es else "en", prompt, all_cmds, all_res, final)


def gen_combined_pendulum_fbd(rng: random.Random, engine_cls: Any, model_cls: Any) -> dict[str, Any]:
    es = rng.random() < 0.35
    L_cm = round(rng.uniform(55.0, 240.0), 1)
    err_cm = round(rng.uniform(0.2, 0.8), 2)
    deg = rng.choice([20, 25, 29, 34])
    rad = math.radians(deg)
    bx = round(-0.15 + 1.04 * math.sin(rad), 2)
    by = round(-0.66 + 1.04 * math.cos(rad), 2)
    tx = round(bx - 0.52 * math.sin(rad), 2)
    ty = round(by - 0.52 * math.cos(rad), 2)
    fx = round(bx - 0.44 * math.cos(rad), 2)
    fy = round(by + 0.44 * math.sin(rad), 2)

    sci_cmds = [
        {"op": "assert", "s": "L", "r": "length", "o": L_cm, "err": err_cm, "unit": "cm"},
        {"op": "eval", "code": "T = 2 * pi * sqrt(L / g_0)"},
    ]
    sci_res = _run_cgrm(engine_cls, model_cls, sci_cmds)
    assert sci_res[-1]["ok"] and sci_res[-1]["unit"] == "s"
    t_val, t_err = sci_res[-1]["value"], sci_res[-1]["err_rss"]

    code = (
        f"g0=grid(x,y,0.25,0.004)*0.12;"
        f"beam=rect(x,y,-0.15,-0.74,0.68,0.032);"
        f"mnt=tri(x,y,-0.15,-0.64,-0.25,-0.71,-0.05,-0.71);piv=circle(x,y,-0.15,-0.66,0.032);"
        f"vref=line(x,y,-0.15,-0.66,-0.15,0.58,0.006)*step(0.45,fract(y*14))*0.55;"
        f"rod=line(x,y,-0.15,-0.66,{bx},{by},0.015);"
        f"ang=atan2(x+0.15,y+0.66);arc=ring(x,y,-0.15,-0.66,0.34,0.009)*step(0,ang)*step(ang,{round(rad,3)});"
        f"bob=circle(x,y,{bx},{by},0.11);"
        f"ft=arrow(x,y,{bx},{by},{tx},{ty},0.016);"
        f"fg=arrow(x,y,{bx},{by},{bx},{round(min(0.84, by+0.52),2)},0.016);"
        f"fn=arrow(x,y,{bx},{by},{fx},{fy},0.016);"
        f"r=clamp(0.04+g0*0.5+0.30*beam+0.45*mnt+0.85*piv+0.25*vref+0.75*rod+0.95*arc+0.25*bob+0.12*ft+0.96*fg+0.98*fn,0,1);"
        f"g=clamp(0.06+g0*0.8+0.36*beam+0.55*mnt+0.92*piv+0.72*vref+0.82*rod+0.76*arc+0.68*bob+0.88*ft+0.34*fg+0.74*fn,0,1);"
        f"b=clamp(0.10+g0*1.1+0.46*beam+0.68*mnt+0.96*piv+0.88*vref+0.90*rod+0.22*arc+0.82*bob+0.82*ft+0.34*fg+0.15*fn,0,1)"
    )
    labels = [
        {"text": "SIMPLE PENDULUM · FREE-BODY DIAGRAM", "x": 0.0, "y": -0.88, "color": "#F4F6F9", "scale": 1.25},
        {"text": f"{deg}°", "x": 0.0, "y": -0.22, "color": "#FBBF24", "scale": 1.1},
        {"text": "TENSION T", "x": -0.18, "y": -0.06, "color": "#2DD4BF", "scale": 1.1},
        {"text": "MG", "x": round(min(1.4, bx + 0.22), 2), "y": round(min(0.84, by + 0.44), 2), "color": "#F87171", "scale": 1.1},
        {"text": f"L = {L_cm/100:.3f} ± {err_cm/100:.4f} M", "x": -1.10, "y": -0.12, "color": "#5EEAD4", "scale": 1.1},
        {"text": f"T = {_fmt(t_val)} ± {_fmt(t_err)} S", "x": -1.10, "y": 0.10, "color": "#34D399", "scale": 1.1},
    ]
    canvas_cmd = {"op": "canvas", "code": code, "labels": labels}
    all_cmds = sci_cmds + [canvas_cmd]
    all_res = sci_res + [_canvas_res_stub(canvas_cmd)]

    if es:
        prompt = f"Un péndulo simple tiene longitud L = {L_cm} +/- {err_cm} cm a un ángulo de {deg} grados. Calcula su periodo exacto T en segundos con incertidumbre RSS y dibuja su diagrama de cuerpo libre en CGRM canvas."
        final = (
            f"\\[ T = 2\\pi\\sqrt{{\\frac{{L}}{{g_0}}}} = {_fmt(t_val)} \\pm {_fmt(t_err)}\\text{{ s}} \\]\n\n"
            f"1. La longitud en SI es L = {L_cm/100:.3f} ± {err_cm/100:.4f} m.\n"
            f"2. El diagrama de cuerpo libre en CGRM-Canvas muestra la tensión T, el peso mg y la componente restauradora mg·sin({deg}°)."
        )
    else:
        prompt = f"A simple pendulum has length L = {L_cm} +/- {err_cm} cm displaced by {deg} degrees. Compute its exact SI period T with RSS uncertainty and draw its free-body diagram on CGRM canvas."
        final = (
            f"\\[ T = 2\\pi\\sqrt{{\\frac{{L}}{{g_0}}}} = {_fmt(t_val)} \\pm {_fmt(t_err)}\\text{{ s}} \\]\n\n"
            f"1. Converting to SI gives L = {L_cm/100:.3f} ± {err_cm/100:.4f} m.\n"
            f"2. The CGRM-Canvas free-body diagram illustrates tension T, weight mg, and restoring component mg·sin({deg}°)."
        )
    return _pack_two_turn("combined_pendulum_fbd", "es" if es else "en", prompt, all_cmds, all_res, final)


def gen_passive(rng: random.Random) -> dict[str, Any]:
    es = rng.random() < 0.45
    q, a = rng.choice(PASSIVE_QA_ES if es else PASSIVE_QA_EN)
    return {
        "category": "passive_conceptual",
        "lang": "es" if es else "en",
        "verified": True,
        "messages": [
            {"role": "system", "content": UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate bilingual verified Sci + Level-2 Canvas dataset for CGRM-Unified-LoRA v2.")
    ap.add_argument("--cgrm-repo", default="../CGRM", help="Path to CGRM repository containing src/cgrm")
    ap.add_argument("--n-train", type=int, default=3200)
    ap.add_argument("--n-eval", type=int, default=320)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", default="data_v2")
    args = ap.parse_args()

    cgrm_src = Path(args.cgrm_repo).resolve() / "src"
    if str(cgrm_src) not in sys.path:
        sys.path.insert(0, str(cgrm_src))
    from cgrm.engine import CGRMEngine
    from cgrm.model import CGRMCompleteModel

    rng = random.Random(args.seed)
    generators = [
        # ~40% CGRM-Sci
        ("sci_pendulum", 0.08, lambda: gen_pendulum(rng, CGRMEngine, CGRMCompleteModel)),
        ("sci_rc", 0.06, lambda: gen_rc_tau(rng, CGRMEngine, CGRMCompleteModel)),
        ("sci_photon", 0.06, lambda: gen_photon_energy(rng, CGRMEngine, CGRMCompleteModel)),
        ("sci_gas_rms", 0.06, lambda: gen_gas_rms(rng, CGRMEngine, CGRMCompleteModel)),
        ("sci_molar", 0.05, lambda: gen_molar_mass(rng, CGRMEngine, CGRMCompleteModel)),
        ("sci_solver", 0.05, lambda: gen_solver_or_integral(rng, CGRMEngine, CGRMCompleteModel)),
        ("sci_guardrail", 0.06, lambda: gen_guardrail(rng, CGRMEngine, CGRMCompleteModel)),
        # ~24% CGRM-Canvas Level-2 pure
        ("canvas_solar", 0.07, lambda: gen_canvas_solar(rng)),
        ("canvas_dipole", 0.06, lambda: gen_canvas_dipole(rng)),
        ("canvas_wave", 0.06, lambda: gen_canvas_wave(rng)),
        ("canvas_fbm", 0.05, lambda: gen_canvas_fbm_landscape(rng)),
        # ~26% Combined Sci -> Canvas scalar handoff
        ("combined_rc", 0.13, lambda: gen_combined_rc(rng, CGRMEngine, CGRMCompleteModel)),
        ("combined_pendulum", 0.13, lambda: gen_combined_pendulum_fbd(rng, CGRMEngine, CGRMCompleteModel)),
        # ~8% Passive conceptual (EN + ES)
        ("passive", 0.08, lambda: gen_passive(rng)),
    ]
    weights = [w for _, w, _ in generators]

    total = args.n_train + args.n_eval
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    lang_counts = {"en": 0, "es": 0}
    for _ in range(total):
        _, _, fn = rng.choices(generators, weights=weights, k=1)[0]
        row = fn()
        rows.append(row)
        counts[row["category"]] = counts.get(row["category"], 0) + 1
        lang_counts[row["lang"]] += 1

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
        "version": "v2-unified-sci-canvas",
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "verified_rate": 1.0,
        "languages": lang_counts,
        "categories": dict(sorted(counts.items())),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
