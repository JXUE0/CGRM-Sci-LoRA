"""Whether what a model wrote answers a question of test.jsonl.

The engines have to accept the command and give the right answer. A right "yes" to another question isn't enough, so the
command is also compared with the one of the question: the same argument with any names, the same notes, the same volume.
"""
from __future__ import annotations

import itertools
import math
import re

from solve import (all_of, atoms, claim, derived, edges, has_cycle, notes, parse, plain, same_up_to_names, solutions, solve_csp, solve_graph,
                   solve_theory, solve_truth, statements, variables)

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
    return [e[:2] for e in links(command)] == [e[:2] for e in links(want)]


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
    if "engine" in want and {t.get("synth", {}).get("engine") for t in command["tracks"]} != set(want["engine"]):
        return "other_question"
    if "waveform" in want and {t.get("synth", {}).get("waveform") for t in command["tracks"]} != {want["waveform"]}:
        return "other_question"
    if "duration" in want and not near(result["duration"]["value"], want["duration"], 0.01):
        return "answer"
    heard = result["strongest_frequencies_hz"]
    return "right" if all(any(near(h, f, 0.01) for h in heard) for f in want.get("heard", [])) else "answer"


def grade_solid(command: dict, result: dict, want: dict) -> str:
    if not near(result["volume"]["value"], want["volume_cm3"], 0.025):
        return "other_question"
    if "mass_g" in want and not near(result["mass"]["value"], want["mass_g"], 0.03):
        return "answer"
    if "size_mm" in want and not all(near(a, b, 0.05) for a, b in zip(sorted(result["size_mm"]), sorted(want["size_mm"]))):
        return "other_question"
    if "pieces" in want and result["separate_pieces"] != want["pieces"]:
        return "other_question"
    if "contact" in want and [c["status"] for c in result.get("contacts", [])] != [want["contact"]]:
        return "other_question"
    if "gap_mm" in want and not near(result["contacts"][0]["gap_mm"], want["gap_mm"], 0.05):
        return "other_question"
    return "right"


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


# --- all ---------------------------------------------------------------------------------------------------------------

OWNER = {**dict.fromkeys(("assert", "eval", "query", "state"), "sci"), **dict.fromkeys(("canvas", "figure"), "canvas"),
         **dict.fromkeys((*TRUTH, "sat", "csp", "deduce", "graph", "theory", "hoare"), "logic"), "audio": "audio", "model3d": "solid", "decompose": "picture"}


def grade(item: dict, commands: list | None, answer: dict | None) -> str:
    """`commands` are the last ones of the model, None if they can't be read. `answer` is what the runner gave for them."""
    if "or" in item["answer"] and commands and grade({**item, "answer": item["answer"]["or"]}, commands, answer) == "right":
        return "right"
    want = item["answer"]
    if commands is None:
        return "unread"
    commands = [c if isinstance(c, dict) else {} for c in commands if not (isinstance(c, dict) and c.get("op") == "explain")]
    if "none" in want:
        return "extra" if commands else "right"
    if not commands:
        return "none"
    mine = [k for k, c in enumerate(commands) if OWNER.get(c.get("op")) == want["pack"]]
    if not mine:
        return "other_tool"
    results = answer["results"][-1]
    if want["pack"] == "sci":
        last = next((results[k] for k in reversed(mine) if commands[k]["op"] == "eval"), None)
        if not last:
            return "none"
        if not last["ok"]:
            return "refused"
        if "bool" in want:
            return "right" if last.get("value") is want["bool"] else "answer"
        return "right" if near(last.get("value"), want["value"], 1e-3) and (last.get("unit") or "1") == want["unit"] else "answer"
    command, result = commands[mine[-1]], results[mine[-1]]
    if not result["ok"]:
        return "refused"
    if want["pack"] == "picture":
        return "right"
    if want["pack"] == "canvas":
        return grade_drawing(answer.get("drawing"), want)
    try:
        if want["pack"] == "logic":
            return grade_logic(command, result, want, answer.get("broken"))
        return (grade_audio if want["pack"] == "audio" else grade_solid)(command, result, want)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        # The engine read it, and the question isn't written like this in any reading.
        return "other_question"


def grade_words(item: dict, reply: str) -> str:
    """For a question whose commands and results are given: does the reply say what they say?"""
    low = reply.lower()
    good = all(re.search(p, low) for p in item["answer"]["says"]) and not any(re.search(p, low) for p in item["answer"].get("never", []))
    return "right" if good and "<cgrm>" not in low else "words"
