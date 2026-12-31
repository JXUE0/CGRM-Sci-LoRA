"""Whether what a model wrote answers a question of test.jsonl.

The engines have to accept the command and give the right answer. A right "yes" to another question isn't enough, so the
command is also compared with the one of the question: the same argument with any names, the same notes, the same volume.
"""
from __future__ import annotations

import itertools
import math
import re

from lab import ran
from solve import (all_of, atoms, claim, derived, edges, has_cycle, notes, parse, plain, same_up_to_names, solutions, solve_csp, solve_graph,
                   solve_theory, solve_truth, statements, tracks, variables)

VERDICTS = {
    "right": "right",
    "none": "wrote no commands",
    "unread": "commands that can't be read",
    "refused": "the engine refused the command",
    "other_tool": "asked another backpack",
    "other_question": "accepted, but it isn't what the question says",
    "answer": "another answer",
    "extra": "wrote commands where there is nothing to check",
    "words": "the reply doesn't say what the engine found",
}
TRUTH = ("entails", "tautology", "equivalent")
SAYS_YES = {"follows", "always_true", "equivalent"}


def near(a, b, share: float) -> bool:
    return isinstance(a, (int, float)) and math.isclose(a, b, rel_tol=share, abs_tol=1e-9)


# --- logic: the same question? ---------------------------------------------------------------------------------------

def renamed(model: list[str], wanted: list[str]) -> dict | None:
    """Pairs the names of the model with those of the question: `Ana`, `ana_seat`, `seat_ana` and `A` are `Ana`.

    Names that have nothing to do with those of the question count in the order in which they come.
    """
    if len(model) != len(wanted):
        return None

    def fits(name: str, w: str) -> bool:
        return plain(w) == plain(name) or bool(re.search(rf"(^|_){re.escape(w.lower())}(_|$)", name.lower()))
    for near_enough in (fits, lambda name, w: plain(w).startswith(plain(name))):
        pairs = {name: [w for w in wanted if near_enough(name, w)] for name in model}
        if all(len(p) == 1 for p in pairs.values()) and len({p[0] for p in pairs.values()}) == len(wanted):
            return {name: p[0] for name, p in pairs.items()}
    return dict(zip(model, wanted)) if all(len(name) == 1 for name in model) else None


def same_csp(command: dict, want: dict) -> bool:
    names = renamed(list(variables(command)), list(variables(want)))
    if names is None:
        return False
    model = {tuple(sorted((names[k], v) for k, v in s.items())) for s in solutions(command)}
    return model == {tuple(sorted(s.items())) for s in solutions(want)}


def same_graph(command: dict, want: dict) -> bool:
    def links(c):
        return sorted({(plain(a), plain(b), float(w)) for a, b, w in edges(c)})
    if want.get("start") is not None:
        ends = [plain(command.get(k)) for k in ("start", "end")] == [plain(want[k]) for k in ("start", "end")]
        return ends and links(command) == links(want)
    asked, wrote = ({e[:2] for e in links(c)} for c in (want, command))
    # A cycle is a cycle read in either direction, so "a depends on b" may point either way when that is all the question asks.
    return wrote == asked or (has_cycle(edges(want)) and {(b, a) for a, b in wrote} == asked)


def same_ranges(command: dict, want: dict) -> bool:
    def ranges(c):
        given = c["inputs"]
        if isinstance(given, dict):
            return {k: tuple(v) for k, v in given.items()}
        return {v["name"]: (min(v["values"]), max(v["values"])) if v.get("values") else (v["min"], v["max"]) for v in given}
    return ranges(command) == ranges(want)


def grade_logic(command: dict, result: dict, answer: dict, broken: str | None) -> str:
    """`broken` is what the engine says of the conditions of the model over a program that does something else."""
    want, op, got = answer["command"], answer["command"]["op"], result["verdict"]
    if command["op"] != op and not (op in TRUTH and command["op"] in TRUTH):
        return "other_tool"
    if op in TRUTH:
        expected = solve_truth(want)
        if "contradict" in expected:
            same = command["op"] == "entails" and same_up_to_names([all_of(command["premises"])], [all_of(want["premises"])])
            return "right" if same and got == expected else "other_question"
        if not same_up_to_names([claim(command)], [claim(want)]):
            return "other_question"
        return "right" if (got in SAYS_YES) == (expected in SAYS_YES) else "answer"
    if op == "sat":
        same = same_up_to_names([parse(command["formula"])], [parse(want["formula"])])
        return "other_question" if not same else "right" if got == solve_truth(want) else "answer"
    if op == "theory":
        def parts(c):
            return [all_of(statements(c, "axioms")), *(parse(g) for g in statements(c, "lemmas") + statements(c, "theorems"))]
        a, b = parts(command), parts(want)
        if len(b) == 1:
            # Whether the axioms agree. A theorem on top of it does no harm if they don't.
            a = a[:1] if got == "axioms_contradict" else a
            same = len(a) == 1 and same_up_to_names(a, b)
        else:
            same = any(same_up_to_names([a[0], *goals], b) for goals in itertools.permutations(a[1:], len(b) - 1)) if len(a) < 7 else False
        return "other_question" if not same else "right" if got == solve_theory(want) else "answer"
    if op == "csp":
        return "other_question" if not same_csp(command, want) else "right" if got in (solve_csp(want), "a_solution") and solutions(want) or got == solve_csp(want) else "answer"
    if op == "deduce":
        asked = {plain(t) for t in re.findall(r"[\w-]+", want["query"])}
        names = {plain(t) for fact in derived(want) for t in fact[1:]} - asked
        found = {plain(t) for f in result.get("found", []) for t in re.findall(r"[\w-]+", f.partition("(")[2] or f)}
        people = {plain(t) for f in want["facts"] for t in re.findall(r"[\w-]+", f.partition("(")[2])}
        if bool(derived(want)) != (got == "derived"):
            return "answer"
        if not derived(want):
            # "They don't say so" is only worth something if the model wrote down all that they do say.
            told = {plain(t) for f in command["facts"] for t in re.findall(r"[\w-]+", f.partition("(")[2])}
            return "right" if people <= told else "other_question"
        return "right" if found & people - asked == names else "answer"
    if op == "graph":
        if not same_graph(command, want):
            return "other_question"
        if got != solve_graph(want):
            return "answer"
        return "right"
    if not same_ranges(command, want) or broken != "breaks":
        return "other_question"
    return "right" if got == answer["verdict"] else "answer"


# --- the other backpacks ----------------------------------------------------------------------------------------------

def grade_audio(command: dict, result: dict, want: dict) -> str:
    if "notes" in want:
        got = notes(command)
        same = len(got) == len(want["notes"]) and all(
            near(a[0], b[0], 0.01) and near(a[1], b[1], 0.01) and (a[2] == b[2] if isinstance(b[2], str) or isinstance(a[2], str) else near(a[2], b[2], 0.003))
            for a, b in zip(got, want["notes"]))
        if not same:
            return "other_question"
    if "engine" in want and {t["engine"] for t in tracks(command)} != set(want["engine"]):
        return "other_question"
    if "duration" in want and not near(result["duration"]["value"], want["duration"], 0.01):
        return "answer"
    heard = [result.get("strongest_frequency", {}).get("value"), *result.get("other_frequencies", {}).get("value", [])]
    return "right" if all(any(near(h, f, 0.01) for h in heard) for f in want.get("heard", [])) else "answer"


def grade_solid(command: dict, result: dict, want: dict) -> str:
    # The engine measures the exact shape and gives four figures.
    if not near(result["volume"]["value"], want["volume_cm3"], 0.005):
        return "other_question"
    if "mass_g" in want and not near(result["mass"]["value"], want["mass_g"], 0.01):
        return "answer"
    if "size_mm" in want and not all(near(a, b, 0.01) for a, b in zip(sorted(result["size_xyz"]["value"]), sorted(want["size_mm"]))):
        return "other_question"
    if "contact" in want and [c["contact"] for c in result.get("contacts", [])] != [want["contact"]]:
        return "other_question"
    if "gap_mm" in want and not near(result["contacts"][0]["gap"]["value"], want["gap_mm"], 0.02):
        return "other_question"
    return "right"


def worth_telling(result: dict) -> list[str]:
    """The warnings about the answer. The files to print a solid can be a little rougher than the numbers, which are exact."""
    return [w for w in result.get("warnings", []) if not w.startswith("The files ")]


GRID = (65, 37)
COLORS = {
    "red": lambda r, g, b: r > 0.5 and g < 0.45 * r and b < 0.45 * r,
    "green": lambda r, g, b: g > 0.4 and r < 0.65 * g and b < 0.75 * g,
    "blue": lambda r, g, b: b > 0.4 and r < 0.65 * b and g < 0.8 * b,
    "yellow": lambda r, g, b: r > 0.6 and g > 0.5 and b < 0.6 * g,
    "orange": lambda r, g, b: r > 0.6 and 0.25 * r < g < 0.8 * r and b < 0.4 * r,
    "white": lambda r, g, b: min(r, g, b) > 0.8,
    "dark": lambda r, g, b: max(r, g, b) < 0.3,
    "light": lambda r, g, b: max(r, g, b) > 0.45,
    "gray": lambda r, g, b: 0.25 < max(r, g, b) < 0.8 and max(r, g, b) - min(r, g, b) < 0.15,
}


def seen(drawing: list[list[str]], x: float, y: float) -> tuple[float, ...]:
    """Red, green, blue and alpha at a point, as in the canvas: x from -1.78 to 1.78 and y from -1 to 1."""
    col = round((x / (16 / 9) + 1) / 2 * (GRID[0] - 1))
    row = round((y + 1) / 2 * (GRID[1] - 1))
    text = drawing[row][col]
    return tuple(int(text[k:k + 2], 16) / 255 for k in (0, 2, 4, 6))


def grade_drawing(drawing: list | None, want: dict) -> str:
    if not drawing:
        return "refused"

    def fits(flip: int) -> bool:
        for x, y, color in want["points"]:
            r, g, b, alpha = seen(drawing, x, flip * y)
            if color == "clear":
                good = alpha < 0.1
            else:
                good = alpha > 0.9 and COLORS[color](r, g, b)
            if not good:
                return False
        return True
    return "right" if fits(1) or want.get("either_way_up") and fits(-1) else "other_question"


def grade_plot(commands: list[dict], want: dict) -> str:
    """A curve has to be the function of the question, and a plot of data needs its data."""
    given = {c["s"]: c["o"] for c in commands if c.get("op") == "assert" and "s" in c and "o" in c}
    code = commands[-1]["code"]
    if "curve" in want:
        formula, low, high = want["curve"]
        parts = arguments(code, "curve")
        if len(parts) < 4:
            return "other_question"
        values = {k: v for k, v in given.items() if isinstance(v, (int, float))}
        body, name, *ends = (p.strip() for p in parts[:4])
        same = all(near(value(e, values), w, 1e-6) for e, w in zip(ends, (low, high)))
        spots = [low + (high - low) * k / 7 for k in range(1, 7)]
        return "right" if same and all(math.isclose(value(body, {**values, name: x}), value(formula, {"x": x}), rel_tol=1e-6, abs_tol=1e-9) for x in spots) else "other_question"
    lists = [v for v in given.values() if isinstance(v, list)]
    fits = "fit" not in want or any("fit_line(" in str(c.get("code")) for c in commands)
    return "right" if all(points in lists for points in want["data"]) and fits and re.search(r"\bplot\(", code) else "other_question"


def arguments(code: str, name: str) -> list[str]:
    """What a program gives to a function: "x, 0, 2*(1+1)" is three things."""
    found = re.search(rf"\b{name}\(", code)
    out, depth = [""], 1
    for c in code[found.end():] if found else "":
        depth += {"(": 1, ")": -1}.get(c, 0)
        if not depth:
            return out
        if c == "," and depth == 1:
            out.append("")
        else:
            out[-1] += c
    return []


def value(formula: str, names: dict) -> float:
    """The value of a formula in Python. Only numbers, operators and the functions of `math`."""
    if not re.fullmatch(r"[\w\s.+*/()-]*", formula) or "__" in formula:
        raise ValueError(formula)
    known = {k: getattr(math, k) for k in ("sin", "cos", "tan", "exp", "log", "sqrt", "pi", "tau", "e")}
    return float(eval(formula, {"__builtins__": {}}, {**known, "abs": abs, **names}))


# --- all ---------------------------------------------------------------------------------------------------------------

OWNER = {**dict.fromkeys(("assert", "eval", "query", "state"), "sci"), **dict.fromkeys(("canvas", "figure"), "canvas"),
         **dict.fromkeys((*TRUTH, "sat", "csp", "deduce", "graph", "theory", "hoare"), "logic"), "audio": "audio", "solid": "solid"}


def grade(item: dict, answer: dict) -> str:
    """`answer` is what the runner gave for the turn. The last command of the right backpack is the one that counts."""
    if "or" in item["answer"] and grade({**item, "answer": item["answer"]["or"]}, answer) == "right":
        return "right"
    want = item["answer"]
    done = [(c, r) for c, r in ran(answer) if c.get("op") != "explain"]
    unread = any(turn["round"] and not turn["commands"] for turn in answer["rounds"])
    if "none" in want:
        return "extra" if done or unread else "right"
    if not done:
        return "unread" if unread else "none"
    mine = [(c, r) for c, r in done if OWNER.get(c.get("op")) == want["pack"]]
    if not mine:
        return "other_tool"
    if want["pack"] == "sci":
        last = next((r for c, r in reversed(mine) if c["op"] == "eval"), None)
        if not last:
            return "none"
        if not last["ok"]:
            return "refused"
        if "bool" in want:
            return "right" if last.get("value") is want["bool"] else "answer"
        return "right" if near(last.get("value"), want["value"], 1e-3) and (last.get("unit") or "1") == want["unit"] else "answer"
    command, result = mine[-1]
    if not result["ok"]:
        return "refused"
    if want["pack"] == "canvas" and "points" in want:
        return grade_drawing(answer.get("drawing"), want)
    try:
        if want["pack"] == "canvas":
            return grade_plot([*(c for c, r in done if r["ok"] and c is not command), command], want)
        if want["pack"] == "logic":
            return grade_logic(command, result, want, answer.get("broken"))
        return (grade_audio if want["pack"] == "audio" else grade_solid)(command, result, want)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, SyntaxError, NameError, ZeroDivisionError):
        # The engine read it, and the question isn't written like this in any reading.
        return "other_question"


def grade_words(item: dict, reply: str) -> str:
    """For a question whose results are given: does the reply say what they say?"""
    low = reply.lower()
    good = all(re.search(p, low) for p in item["answer"]["says"]) and not any(re.search(p, low) for p in item["answer"].get("never", []))
    return "right" if good and "<cgrm>" not in low else "words"
