"""Write the version 3 training data: train.jsonl, valid.jsonl and stats.json.

    python v3/make_train.py --cgrm-repo ../CGRM

Every result comes from CGRM, and every one is also worked out in Python. If one differs, nothing is written.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

import chat
from common import HERE, Engine, bent, commands, exact, read_jsonl, rss, write_jsonl
from quantities import Quantity, draw
from topics import TOPICS

SEED = 2027
GUIDE = (HERE / "figure_guide.md").read_text(encoding="utf-8").strip()
RESULTS = ("<res>{}</res>\nIf any command returned ok=false, emit a corrected <cgrm>...</cgrm> block; otherwise write your "
           "final answer using the exact verified values and units above, and pass on any WARNING in their notes.")

OPENINGS = {"en": ["", "", "", "", "", "Quick question: ", "Please help me with this. ", "Homework: ", "For a report: "],
            "es": ["", "", "", "", "", "Una duda rápida: ", "Ayúdame con esto. ", "Deberes: ", "Para un informe: "]}

# What CGRM's notes say, in the words of the final answer. Matched by the start of the note.
NOTES = {
    "mean: err_rss comes from the err of the points": ("The error comes from the error of each point, not from their scatter.", "El error viene del error de cada punto, no de su dispersión."),
    "stdev: sample": ("", ""),  # the sentence already says which one it is
    "pstdev: population": ("", ""),
    "sem: ": ("It comes from the scatter of the values.", "Sale de la dispersión de los valores."),
    "fit_line: every point weighs the same": ("Every point weighs the same.", "Todos los puntos pesan lo mismo."),
    "fit_line: WARNING": ("Careful: the points are further from the line than their errors explain.", "Cuidado: los puntos se alejan de la recta más de lo que explican sus errores."),
    "fit_line: points weigh": ("Each point weighs according to its error.", "Cada punto pesa según su error."),
    "fit_poly: every point weighs the same": ("Every point weighs the same.", "Todos los puntos pesan lo mismo."),
    "fit_curve: every point weighs the same": ("Every point weighs the same.", "Todos los puntos pesan lo mismo."),
    "fit_curve: best fit near": ("Other fits may exist far from the starting values.", "Puede haber otros ajustes lejos de los valores iniciales."),
    "t_test: ": ("The test assumes normal data.", "La prueba supone datos normales."),
    "t_test_paired: ": ("The test assumes normal differences.", "La prueba supone diferencias normales."),
    "chi2_test: ": ("Degrees of freedom: categories minus one.", "Grados de libertad: categorías menos uno."),
    "The formula bends": ("", ""),  # the interval says it
    "anova: ": ("It assumes normal groups with the same variance, and doesn't say which mean differs.", "Supone grupos normales con la misma varianza y no dice qué media es distinta."),
}


# --- Lists of data that depend on each other --------------------------------------------------------------------------

def ladder(rng: random.Random, n: int, unit: str = "") -> Quantity:
    """n growing values: regular or not, whole or with one decimal."""
    step = rng.choice([Decimal(1), Decimal(2), Decimal(5), Decimal("0.5")])
    start = rng.choice([Decimal(0), step])
    values = [start + step * k for k in range(n)]
    if rng.random() < 0.4:
        values = sorted({v + rng.choice([0, 0, 1]) * step / 2 for v in values})
    return Quantity([v.normalize() + 0 for v in values], unit)


def noisy(rng: random.Random, x: list[Decimal], f: Any, spread: float, digits: int) -> list[Decimal]:
    return [round(Decimal(f(float(v)) + rng.gauss(0, spread)), digits) for v in x]


def group(rng: random.Random, centre: float, spread: float, n: int, unit: str = "", digits: int = 1) -> Quantity:
    return Quantity([round(Decimal(rng.gauss(centre, spread)), digits) for _ in range(n)], unit)


def make(kind: str, rng: random.Random) -> dict[str, Quantity]:
    n = rng.randint(4, 7)
    if kind == "line":
        slope, x = rng.uniform(0.4, 6) * rng.choice([1, 1, -1]), ladder(rng, n)
        return {"x": x, "y": Quantity(noisy(rng, x.value, lambda v: rng_offset + slope * v, 0.3, 1))} if (rng_offset := rng.uniform(1, 40)) else {}
    if kind in ("motion", "motion_err"):
        t, (unit, top) = ladder(rng, n, rng.choice(["s", "s", "min"])), rng.choice([("m", 6), ("cm", 40), ("km", 2)])
        speed = rng.uniform(top / 6, top)
        err = Decimal(rng.choice(["0.1", "0.2", "0.3"])) if kind == "motion_err" else None
        return {"t": t, "d": Quantity(noisy(rng, t.value, lambda v: speed * v + top / 9, float(err or top / 60), 1), unit, err)}
    if kind == "parabola":
        n = max(n, 5)
        a, b, c, x = rng.uniform(-3, 3) or 1, rng.uniform(-8, 8), rng.uniform(0, 20), ladder(rng, n)
        return {"x": x, "y": Quantity(noisy(rng, x.value, lambda v: a * v * v + b * v + c, 0.2, 1))}
    if kind == "decay":
        n = max(n, 5)
        x, top = ladder(rng, n, rng.choice(["", "", "s", "min"])), rng.uniform(5, 90)
        rate = rng.uniform(0.8, 2.2) / float(max(x.value))
        return {"x": x, "y": Quantity(noisy(rng, x.value, lambda v: top * math.exp(-rate * v), top / 120, 1), rng.choice(["", "", "V"]))}
    if kind == "michaelis":
        top, half = rng.uniform(5, 90), rng.uniform(1.5, 6)
        x = Quantity([Decimal(v) for v in rng.choice([["1", "2", "4", "8", "16"], ["0.5", "1", "2.5", "5", "10", "20"], ["1", "3", "5", "10", "15", "25"]])], rng.choice(["", "mmol/L"]))
        return {"x": x, "y": Quantity(noisy(rng, x.value, lambda v: top * v / (half + v), top / 100, 1))}
    unit = rng.choice(["", "", "g", "s", "mm"])
    if kind == "groups":
        centre = rng.uniform(10, 90)
        return {"a": group(rng, centre, 1.5, n, unit), "b": group(rng, centre + rng.choice([0, 1.5, 4]), 1.5, rng.randint(4, 7), unit)}
    if kind == "one":
        return {"a": group(rng, rng.choice([49, 50, 51]), 1, n)}
    if kind == "pairs":
        first, shift = group(rng, rng.uniform(40, 120), 8, n, unit, 0), rng.choice([0, 2, 5])
        return {"a": first, "b": Quantity([v - rng.randint(shift - 2, shift + 2) for v in first.value], unit)}
    if kind == "counts":
        n, each = rng.randint(3, 6), rng.choice([20, 25, 30, 50])
        shares = rng.choice([[each] * n, [each * (k + 1) for k in range(n)]])
        seen = [round(rng.gauss(e, math.sqrt(e) * rng.choice([0.7, 1.4]))) for e in shares]
        seen[-1] += sum(shares) - sum(seen)
        return {"o": Quantity([Decimal(max(1, v)) for v in seen]), "e": Quantity([Decimal(v) for v in shares])}
    if kind == "three":
        centre, shift = rng.uniform(10, 90), rng.choice([0, 0, 4])
        return {k: group(rng, centre + (shift if k == "b" else 0), 1.5, rng.randint(4, 5), unit) for k in "abc"}
    raise ValueError(kind)


# --- One example -------------------------------------------------------------------------------------------------------

def literal(v: Decimal, is_hex: bool) -> str:
    if is_hex:
        return f"0x{int(v):x}"
    return Quantity(v).short() if v >= 0 else f"({Quantity(v).short()})"


def build(topic: dict[str, Any], lang: str, sentence: str, rng: random.Random) -> dict[str, Any] | None:
    """A question with its commands and its answer in Python, or None when the drawn data make no sense."""
    data = make(topic["make"], rng) if topic.get("make") not in (None, "claim") else {}
    data |= draw(topic["spec"], rng, topic.get("near", True))
    if topic.get("make") == "claim":
        product = data["a"].value * data["b"].value
        data["c"] = Quantity(product + rng.choice([0, 0, 1, -1, 10, -10, 100]))
    for q in data.values():
        if isinstance(q.value, list) and len(set(q.value)) < 3 and "o" not in data and "x" not in data:
            return None
    big = {k for k in data if topic.get("hex") and k in "ab"}
    numbers = {k: int(q.value) if k in big or topic.get("hex") else q.si() for k, q in data.items()}
    if topic.get("skip") and topic["skip"](**numbers):
        return None

    code, extra = topic["code"], topic.get("code_pre", "")
    formula = None
    if "formulas" in topic:
        formula = rng.choice(list(topic["formulas"]))
        code = re.sub(r"\(X\)", f"({formula})", code).replace('"X"', f'"{formula}"')
    if "title" in topic:
        code = code.replace(topic["title"][0], topic["title"][lang == "es"])

    decimals = any("." in q.short() for q in data.values())
    comma = lang == "es" and rng.random() < 0.6
    text = sentence
    for name, q in data.items():
        while f"{{{name}}}" in text:
            shown = f"0x{int(q.value):x}" if name in big else q.text(lang, rng, comma)
            text = text.replace(f"{{{name}}}", shown, 1)
    text = text.replace("{X}", formula or "")
    text = rng.choice(OPENINGS[lang]) + text

    if topic.get("inline") or topic.get("hex") or topic.get("alone"):
        for name, q in data.items():
            code = re.sub(rf"(?<![\w.]){name}(?![\w(])", literal(q.value, name in big), code)
        short = extra + ("" if code.startswith("=>") else " => ") + code
    else:
        used = {k: q for k, q in data.items() if k != topic.get("repeat")}
        parts = [f"{k}={q.short()}" for k, q in used.items()] + ([extra] if extra else [])
        short = "; ".join(parts) + ("" if code.startswith("=>") else " => ") + code
    written = commands(short)
    if "repeat" in topic:
        written[-1]["repeat"] = int(data[topic["repeat"]].value)

    want: dict[str, Any] = {}
    if "refused" in topic:
        want = {"refused": topic["refused"]}
    elif topic["group"] != "plot":
        want = expected(topic, data, numbers, topic["formulas"][formula] / 1000 if formula else None)
    return {"topic": topic, "lang": lang, "question": text, "commands": written, "want": want, "comma": comma and decimals}


def expected(topic: dict[str, Any], data: dict[str, Quantity], numbers: dict[str, Any], molar: float | None) -> dict[str, Any]:
    """The answer without CGRM: value and, when the data have uncertainties, its uncertainty."""
    check, kind = topic["check"], topic.get("make")
    if kind == "claim":
        return {"bool": numbers["a"] * numbers["b"] == numbers["c"]}
    if kind == "motion_err":
        # Every point has the same error, so the fit is the plain one, with the textbook error of its slope.
        t = np.array(numbers["t"])
        return {"value": np.polyfit(t, numbers["d"], 1)[0], "err": data["d"].si_err() / math.sqrt(((t - t.mean()) ** 2).sum())}
    if kind in ("decay", "michaelis"):
        from scipy import optimize
        x, y = np.array(numbers["x"]), np.array(numbers["y"])
        curve, start = ((lambda v, a, k: a * np.exp(-k * v)), (max(y), 1 / max(x))) if kind == "decay" else ((lambda v, a, k: a * v / (k + v)), (max(y), x.mean()))
        return {"value": optimize.curve_fit(curve, x, y, start, xtol=1e-14, ftol=1e-14, maxfev=5000)[0][1], "tolerance": 1e-4}
    extra = {"Mm": molar} if molar is not None else {}
    names = [k for k in data]
    if check.__code__.co_varnames[:check.__code__.co_argcount][-1:] != ("Mm",):
        extra = {}
    if any(isinstance(numbers[k], list) for k in names):
        value = check(**numbers, **extra)
        err = next((q.si_err() / math.sqrt(len(q.value)) for q in data.values() if q.err), None)
        return {"value": float(value)} | ({"err": err} if err else {})
    value = check(**numbers, **extra)
    if isinstance(value, bool):
        return {"bool": value}
    if any(q.err for q in data.values()):
        measured = [(numbers[k], data[k].si_err()) for k in names]

        def f(*v: float) -> float:
            return check(**dict(zip(names, v)), **extra)
        value, err = rss(f, *measured)
        return {"value": value, "err": err, "bent": lambda: bent(f, *measured)}
    return {"value": float(value)}


def disagreement(example: dict[str, Any], results: list[dict[str, Any]]) -> str | None:
    want, topic = example["want"], example["topic"]
    failed = next((r for r in results if not r["ok"]), None)
    if "refused" in want:
        ok = failed and failed["code"] == want["refused"] and "is not defined" not in failed["error"] and "Unknown SI unit" not in failed["error"]
        return None if ok else f"should be refused, CGRM says {failed or results[-1]}"
    if failed:
        return failed["error"]
    if not want:
        return None  # a plot
    last = results[-1]
    if "bool" in want:
        return None if last["value"] is want["bool"] else f"CGRM says {last['value']}"
    got = last.get(topic.get("field", "value"))
    close = isinstance(got, (int, float)) and math.isclose(got, want["value"], rel_tol=want.get("tolerance", 1e-6), abs_tol=1e-9 if abs(want["value"]) < 1e-6 and topic["group"] == "fits" else 0)
    if not close:
        return f"CGRM says {got}, Python says {want['value']}"
    if "err" in want:
        # Where the formula bends, CGRM uses fewer points than `bent`: the two shown digits are the same.
        err, close = (want["bent"](), 1e-2) if last.get("nonlinear") else (want["err"], 1e-3)
        if not math.isclose(last.get("err_rss", 0), err, rel_tol=close):
            return f"CGRM says ± {last.get('err_rss')}, Python says ± {err}"
    return None


# --- The final sentence ------------------------------------------------------------------------------------------------

def show(value: float, err: float | None = None) -> str:
    """The value as a person would report it: to the size of its uncertainty, or to four significant digits."""
    if err:
        place = 1 - math.floor(math.log10(err))
        if -6 < place <= 9 and abs(value) < 1e6:
            return f"{round(value, place):.{max(place, 0)}f} ± {round(err, place):.{max(place, 0)}f}"
        return f"{value:.4g} ± {err:.2g}".replace("e+", "e")
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    if 1000 <= abs(value) < 1e6:
        return f"{value:.1f}"
    text = f"{value:.4g}"
    return re.sub(r"e([+-])0*(\d+)", lambda m: "e" + ("-" if m[1] == "-" else "") + m[2], text)


PRETTY = {"^2": "²", "^3": "³", "*": "·"}


def final(example: dict[str, Any], results: list[dict[str, Any]]) -> str:
    topic, es = example["topic"], example["lang"] == "es"
    say = topic["say"][es]
    if "refused" in topic:
        return say
    last = results[-1]
    if last["kind"] == "bool":
        return say.split("|")[not last["value"]]
    if topic.get("say_p"):
        p, small = last["p"], last["p"] < 0.05
        text = say.format(show(p) if p >= 1e-4 else f"{p:.1e}".replace("e-0", "e-"))
        text += (" Está por debajo de 0.05, así que la diferencia es significativa al 5 %." if small else " No está por debajo de 0.05, así que estos datos no muestran una diferencia.") if es else (
            " It is below 0.05, so the difference is significant at the 5% level." if small else " It is not below 0.05, so these data don't show a difference.")
    else:
        # The uncertainty of CODATA constants is far below the four digits shown here.
        given = any("err" in c for c in example["commands"]) or topic["group"] == "fits"
        value = last["hex"] if topic.get("hex") and not topic.get("decimal") else show(last["value"], last.get("err_rss") if given else None)
        if last.get("nonlinear"):
            value = value.split(" ± ")[0]  # the interval below says it better
        unit = last.get("unit", "1")
        if unit == "1/s" and re.search("frec|fundamental", topic["say"][1].lower()):
            unit = "Hz"
        for plain, pretty in PRETTY.items():
            unit = unit.replace(plain, pretty)
        text = say.format(value if unit == "1" or topic.get("rate") else f"{value} {unit}")
    if bend := last.get("nonlinear"):
        low, high = (show(float(f"{v:.3g}")) for v in bend["interval_95"])
        unit = "" if unit == "1" else f" {unit}"
        text += (f" La fórmula se curva dentro de esos errores: el 95 % de los resultados cae entre {low} y {high}{unit}." if es
                 else f" The formula bends within these errors: 95% of the results fall between {low} and {high}{unit}.")
    if example["comma"]:
        text = re.sub(r"(?<=\d)\.(?=\d)", ",", text)
    seen: list[str] = []
    for r in results:
        for note in r.get("notes", []):
            words = next((v[es] for k, v in NOTES.items() if note.startswith(k)), None)
            if words is None:
                raise SystemExit(f"CGRM has a new note: {note!r}. Add it to NOTES.")
            if words and words not in seen:
                seen.append(words)
    return " ".join([text, *seen])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cgrm-repo", type=Path, default=Path("../CGRM"))
    ap.add_argument("--each", type=int, default=3, help="examples for each wording")
    args = ap.parse_args()
    rng, engine = random.Random(SEED), Engine(args.cgrm_repo)

    seen = {exact(r["question"]) for r in read_jsonl(HERE / "test.jsonl")}
    examples: list[dict[str, Any]] = []
    for topic in TOPICS:
        # One wording of every fourth topic is kept for validation, and is not used for training at all.
        held = rng.randrange(len(topic["en"] + topic["es"])) if rng.random() < 0.25 else -1
        for k, (lang, sentence) in enumerate([("en", s) for s in topic["en"]] + [("es", s) for s in topic["es"]]):
            made = 0
            for _ in range(200):
                example = build(topic, lang, sentence, rng)
                if example is None or exact(example["question"]) in seen:
                    continue
                seen.add(exact(example["question"]))
                example["sentence"] = sentence
                example["split"] = "valid" if k == held else "train"
                examples.append(example)
                made += 1
                if made == args.each:
                    break

    outcomes = engine.run([e["commands"] for e in examples])
    problems = [f"{e['question']}\n    {json.dumps(e['commands'], ensure_ascii=False)}\n    {p}" for e, r in zip(examples, outcomes) if (p := disagreement(e, r))]
    if problems:
        raise SystemExit("\n".join(problems[:20]) + f"\n{len(problems)} of {len(examples)} answers are wrong. Nothing was written.")

    rows = []
    prompts = engine.prompts([e["question"] for e in examples])
    for example, results, system in zip(examples, outcomes, prompts):
        plot = example["topic"]["group"] == "plot"
        messages = [{"role": "system", "content": f"{system}\n{GUIDE}" if plot else system}, {"role": "user", "content": example["question"]},
                    {"role": "assistant", "content": f"<cgrm>{json.dumps(example['commands'], ensure_ascii=False, separators=(',', ':'))}</cgrm>"}]
        if not plot:  # what comes back after a plot depends on the program that draws it
            messages += [{"role": "user", "content": RESULTS.format(json.dumps(results, ensure_ascii=False, separators=(",", ":")))},
                         {"role": "assistant", "content": final(example, results)}]
        rows.append({"group": example["topic"]["group"], "lang": example["lang"], "split": example["split"], "sentence": example["sentence"], "messages": messages})
    talk = [(lang, q, a, opening + q) for lang, pairs in (("en", chat.EN), ("es", chat.ES)) for q, a in pairs
            for opening in ("", rng.choice([o for o in OPENINGS[lang] if o]))]
    held = {q for _, q, _, _ in talk if rng.random() < 0.08}
    for (lang, sentence, answer, question), system in zip(talk, engine.prompts([t[3] for t in talk])):
        rows.append({"group": "no calculation", "lang": lang, "split": "valid" if sentence in held else "train", "sentence": sentence,
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}, {"role": "assistant", "content": answer}]})

    rng.shuffle(rows)
    stats: dict[str, Any] = {"seed": SEED, "topics": len(TOPICS)}
    for split in ("train", "valid"):
        part = [{k: v for k, v in r.items() if k not in ("split", "sentence")} for r in rows if r["split"] == split]
        write_jsonl(HERE / f"{split}.jsonl", part)
        stats[split] = {"examples": len(part), "wordings": len({r["sentence"] for r in rows if r["split"] == split}),
                        "languages": dict(sorted(Counter(r["lang"] for r in part).items())), "groups": dict(sorted(Counter(r["group"] for r in part).items()))}
    (HERE / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"{len(examples)} calculations, and CGRM and Python agree on all of them")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
