"""The questions of each backpack solved again in Python, without its engine.

Logic: every case is tried. Audio: the notes are turned into times and frequencies. 3D: the volume comes from the formula of
each shape. The scripts compare these answers with those of the engines, and the grader uses them to read what a model wrote.
"""
from __future__ import annotations

import heapq
import itertools
import math
import re
import unicodedata
from functools import lru_cache

# --- true or false -------------------------------------------------------------------------------------------------

TOKEN = re.compile(r"\s*(<->|<=>|->|=>|&&|\|\||==|!=|[()!~&|^]|[A-Za-z_]\w*|[01])")
WORDS = {"not": "!", "and": "&&", "or": "||", "xor": "^", "implies": "->", "iff": "<->", "~": "!", "&": "&&", "|": "||", "=>": "->", "<=>": "<->"}
# From the loosest to the tightest, as in the engine.
LEVELS = [("<->",), ("->",), ("||",), ("&&",), ("^",), ("==", "!=")]


SYMBOLS = {"¬": "!", "∧": "&&", "∨": "||", "⊕": "^", "→": "->", "⇒": "->", "↔": "<->", "⇔": "<->", "/\\": "&&", "\\/": "||"}


@lru_cache(maxsize=None)
def parse(text: str):
    for symbol, word in SYMBOLS.items():
        text = text.replace(symbol, word)
    tokens, at = [], 0
    while at < len(text.rstrip()):
        found = TOKEN.match(text, at)
        if not found:
            raise ValueError(f"can't read {text[at:]!r}")
        word = found[1]
        tokens.append(WORDS.get(word.lower(), word))
        at = found.end()

    def level(k: int):
        if k == len(LEVELS):
            return one()
        left = level(k + 1)
        while tokens and tokens[0] in LEVELS[k]:
            op = tokens.pop(0)
            if op == "->":
                return (op, left, level(k))  # a -> b -> c is a -> (b -> c)
            left = (op, left, level(k + 1))
        return left

    def one():
        if not tokens:
            raise ValueError(f"{text!r} ends too soon")
        word = tokens.pop(0)
        if word == "!":
            return ("!", one())
        if word == "(":
            inside = level(0)
            if not tokens or tokens.pop(0) != ")":
                raise ValueError(f"a ) is missing in {text!r}")
            return inside
        if word.lower() in ("true", "1"):
            return True
        if word.lower() in ("false", "0"):
            return False
        if not re.match(r"[A-Za-z_]", word):
            raise ValueError(f"{word!r} is out of place in {text!r}")
        return word

    tree = level(0)
    if tokens:
        raise ValueError(f"{tokens[0]!r} is out of place in {text!r}")
    return tree


def atoms(tree) -> set[str]:
    if isinstance(tree, bool):
        return set()
    return {tree} if isinstance(tree, str) else set().union(*(atoms(t) for t in tree[1:]))


def holds(tree, case: dict) -> bool:
    if isinstance(tree, bool):
        return tree
    if isinstance(tree, str):
        return case[tree]
    if tree[0] == "!":
        return not holds(tree[1], case)
    a, b = holds(tree[1], case), holds(tree[2], case)
    return {"&&": a and b, "||": a or b, "->": not a or b, "<->": a == b, "==": a == b, "^": a != b, "!=": a != b}[tree[0]]


def all_of(formulas: list[str]):
    trees = [parse(f) for f in formulas]
    out = True
    for t in trees:
        out = t if out is True else ("&&", out, t)
    return out


def cases(names: list[str]):
    return [dict(zip(names, values)) for values in itertools.product([False, True], repeat=len(names))]


def table(trees: list, names: list[str]) -> list[tuple]:
    """For each case, whether each formula holds."""
    return [tuple(holds(t, c) for t in trees) for c in cases(names)]


def same_up_to_names(a: list, b: list, limit: int = 6) -> bool:
    """Whether two lists of formulas say the same with other names, also when a name says the opposite."""
    names_a, names_b = (sorted(set().union(*(atoms(t) for t in trees))) for trees in (a, b))
    if len(names_a) != len(names_b) or len(names_a) > limit:
        return False
    n = len(names_a)
    ta, tb = table(a, names_a), table(b, names_b)
    if sorted(ta) != sorted(tb):
        return False
    for order in itertools.permutations(range(n)):
        # Bit k of a case of `a` is the bit order[k] of a case of `b`.
        moved = [sum(((i >> (n - 1 - k)) & 1) << (n - 1 - order[k]) for k in range(n)) for i in range(2 ** n)]
        for flip in range(2 ** n):
            if all(ta[i] == tb[moved[i] ^ flip] for i in range(2 ** n)):
                return True
    return False


def claim(command: dict):
    """An argument, a formula that should always hold and two conditions that should be the same, as one formula."""
    op = command["op"]
    if op == "entails":
        return ("->", all_of(command["premises"]), parse(command["conclusion"]))
    if op == "tautology":
        return parse(command["formula"])
    return ("<->", parse(command["lhs"]), parse(command["rhs"]))


def solve_truth(command: dict) -> str:
    op = command["op"]
    if op == "sat":
        tree = parse(command["formula"])
        return "possible" if any(r[0] for r in table([tree], sorted(atoms(tree)))) else "impossible"
    if op == "entails":
        premises = all_of(command["premises"])
        if not any(r[0] for r in table([premises], sorted(atoms(premises)))):
            return "premises_contradict"
    tree = claim(command)
    always = all(r[0] for r in table([tree], sorted(atoms(tree))))
    return {"entails": ("does_not_follow", "follows"), "tautology": ("not_always", "always_true"), "equivalent": ("not_equivalent", "equivalent")}[op][always]


def statements(command: dict, key: str) -> list[str]:
    return [s if isinstance(s, str) else s["statement"] for s in command.get(key) or []]


def solve_theory(command: dict) -> str:
    axioms = all_of(statements(command, "axioms"))
    if not any(r[0] for r in table([axioms], sorted(atoms(axioms)))):
        return "axioms_contradict"
    goals = [("->", axioms, parse(g)) for g in statements(command, "lemmas") + statements(command, "theorems")]
    if not goals:
        return "axioms_agree"
    return "all_follow" if all(all(r[0] for r in table([g], sorted(atoms(g)))) for g in goals) else "some_fail"


# --- whole numbers under conditions ---------------------------------------------------------------------------------

def variables(command: dict) -> dict[str, list[int]]:
    given = command["variables"]
    return dict(given) if isinstance(given, dict) else {v["name"]: v["domain"] for v in given}


def solutions(command: dict, limit: int = 2_000_000) -> list[dict]:
    domains = variables(command)
    if math.prod(len(d) for d in domains.values()) > limit:
        raise ValueError("too many cases")
    tests = []
    for text in command.get("constraints") or []:
        if not re.fullmatch(r"[\w\s+\-*()<>=!]+", text):
            raise ValueError(f"can't read {text!r}")
        tests.append(compile(re.sub(r"(?<![<>=!])=(?!=)", "==", text).strip(), text, "eval"))
    groups = command.get("all_different") or []
    out = []
    for values in itertools.product(*domains.values()):
        case = dict(zip(domains, values))
        if all(len({case[n] for n in g}) == len(g) for g in groups) and all(eval(t, {"__builtins__": {}, "abs": abs}, case) for t in tests):
            out.append(case)
    return out


def solve_csp(command: dict) -> str:
    found = len(solutions(command))
    return "no_solution" if not found else "one_solution" if found == 1 and command.get("max_solutions", 2) != 1 else "a_solution"


# --- facts and rules ------------------------------------------------------------------------------------------------

ATOM = re.compile(r"\s*([\w-]+)\s*\(([^()]*)\)\s*\.?\s*")


def atom(text: str) -> tuple:
    found = ATOM.fullmatch(text)
    if not found:
        raise ValueError(f"can't read {text!r}")
    return (found[1], *(a.strip() for a in found[2].split(",")))


def free(term: str) -> bool:
    return term == "_" or term[0] == "?" or term[0].isupper()


def match(pattern: tuple, fact: tuple, known: dict) -> dict | None:
    if len(pattern) != len(fact) or pattern[0] != fact[0]:
        return None
    known = dict(known)
    for p, f in zip(pattern[1:], fact[1:]):
        if p in ("_", "?"):
            continue
        if free(p):
            if known.setdefault(p, f) != f:
                return None
        elif p != f:
            return None
    return known


def derived(command: dict) -> list[tuple]:
    """What the facts and the rules give for the query."""
    facts = {atom(f) for f in command["facts"]}
    rules = []
    for rule in command.get("rules") or []:
        head, body = rule.split(":-")
        rules.append((atom(head), [atom(a) for a in re.findall(r"[\w-]+\s*\([^()]*\)", body)]))
    while True:
        new = set()
        for head, body in rules:
            ways = [{}]
            for condition in body:
                ways = [w for k in ways for f in facts if (w := match(condition, f, k)) is not None]
            new |= {(head[0], *(k.get(t, t) for t in head[1:])) for k in ways}
        if new <= facts:
            break
        facts |= new
    query = atom(command["query"])
    return sorted(f for f in facts if match(query, f, {}) is not None)


# --- graphs ---------------------------------------------------------------------------------------------------------

def edges(command: dict) -> list[tuple]:
    out = [(e["from"], e["to"], e.get("weight", 1)) if isinstance(e, dict) else (*e, 1)[:3] for e in command["edges"]]
    return out if command.get("directed", True) else out + [(b, a, w) for a, b, w in out]


def shortest(command: dict) -> float | None:
    """The length of the shortest route."""
    links = edges(command)
    queue, seen = [(0, str(command["start"]))], set()
    while queue:
        far, node = heapq.heappop(queue)
        if node == str(command["end"]):
            return far
        if node not in seen:
            seen.add(node)
            for a, b, w in links:
                if str(a) == node:
                    heapq.heappush(queue, (far + w, str(b)))
    return None


def has_cycle(links: list[tuple]) -> bool:
    left = {n for e in links for n in e[:2]}
    while True:
        first = {n for n in left if not any(b == n and a in left for a, b, _ in links)}
        if not first:
            return bool(left)
        left -= first


def solve_graph(command: dict) -> str:
    if command.get("start") is not None:
        return "no_path" if shortest(command) is None else "shortest_path"
    return "cycle" if has_cycle(edges(command)) else "no_cycles"


# --- sound ----------------------------------------------------------------------------------------------------------

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch(name: str) -> float | str:
    """The frequency of a note, or the name of a drum."""
    if hz := re.fullmatch(r"([\d.]+)\s*[hH][zZ]", name):
        return float(hz[1])
    if note := re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d)", name):
        step = STEPS[note[1].upper()] + {"#": 1, "b": -1, "": 0}[note[2]]
        return 440 * 2 ** ((12 * (int(note[3]) + 1) + step - 69) / 12)
    drums = {"bd": "kick", "sd": "snare", "hh": "hihat", "hat": "hihat", "cp": "clap", "timp": "timpani"}
    return drums.get(name.lower(), name.lower())


SPANISH = {"do": "C", "re": "D", "mi": "E", "fa": "F", "sol": "G", "la": "A", "si": "B"}


def tracks(command: dict) -> list[dict]:
    """The tracks of a command in one form, however short it was written. Lab reads all of them."""
    out = []
    for track in command.get("tracks") or [command]:
        synth = track.get("synth")
        synth = synth if isinstance(synth, dict) else {"engine": synth} if synth else {}
        code = track.get("math_code") or synth.get("math_code")
        engine = "math" if code and not track.get("pattern") else synth.get("engine") or track.get("engine") or ("math" if code else "subtractive")
        out.append({**{k: track[k] for k in ("start_beat", "repeat", "pattern") if track.get(k)}, "engine": engine})
    return out


def notes(command: dict) -> list[tuple]:
    """Each note as (start in seconds, length in seconds, frequency or drum), in order."""
    beat = 60 / float(command.get("bpm", 100))
    out = []
    for track in tracks(command):
        at = track.get("start_beat", 0)
        # C4,E4:2 is a chord, as [C4,E4]:2.
        score = " ".join(re.sub(r"^([^\[\]:]+,[^\[\]:]+)(:.*)$", r"[\1]\2", t) for t in re.sub(r",\s+", ",", track.get("pattern") or "").split())
        for _ in range(track.get("repeat", 1)):
            for token in re.findall(r"\[[^\]]*\][^\s\[]*|[^\s,\[\]]+", score):
                head, _, _ = token.partition("@")
                body = re.fullmatch(r"(\[.*\]|[^:]+)(?::([\d.]+))?", head)
                if not body:
                    raise ValueError(f"can't read {token!r}")
                inner = re.split(r"[,\s]+", body[1].strip("[] "))
                inside = [float(x.split(":")[1]) for x in inner if ":" in x]
                beats = float(body[2]) if body[2] else max(inside, default=1.0)
                if body[1] not in ("~", "r"):
                    out += [(round(at * beat, 4), round(beats * beat, 4), pitch(re.sub(r"^(do|re|mi|fa|sol|la|si)(?=[#b♯♭]?\d)", lambda m: SPANISH[m[0].lower()], v.split(":")[0], flags=re.I))) for v in inner]
                at += beats
    return sorted(out, key=lambda n: (n[0], str(type(n[2])), n[2], n[1]))


# --- solids ---------------------------------------------------------------------------------------------------------

DENSITY = {"pla": 1.24, "petg": 1.27, "abs": 1.04, "aluminum_6061": 2.70, "steel_304": 7.93, "titanium_ti64": 4.43, "copper": 8.96, "brass": 8.50,
           "carbon_fiber": 1.55, "oak_wood": 0.75, "glass": 2.23, "silicon": 2.33}


def box(x, y, z):
    return x * y * z


def cylinder(r, h):
    return math.pi * r * r * h


def sphere(r):
    return 4 / 3 * math.pi * r ** 3


def cone(r1, r2, h):
    return math.pi * h / 3 * (r1 * r1 + r1 * r2 + r2 * r2)


def torus(major, minor):
    return 2 * math.pi ** 2 * major * minor ** 2


def capsule(r, h):
    return cylinder(r, h) + sphere(r)


def hexagon(flat, h):
    """`flat` goes from the center to a flat side."""
    return 2 * math.sqrt(3) * flat ** 2 * h


# --- words ----------------------------------------------------------------------------------------------------------

def plain(text: object) -> str:
    """Without capitals, accents, spaces or _."""
    text = unicodedata.normalize("NFD", str(text).lower())
    return "".join(c for c in text if c.isalnum())
