"""What the test and the training data share: short notation for commands, the engine, and how to compare wordings."""
from __future__ import annotations

import itertools
import json
import math
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Command = dict[str, Any]

_NUMBER = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
_ASSERT = re.compile(rf"^\s*(\w+)\s*=\s*(\[[^\]]*\]|{_NUMBER})\s*(?:±\s*(\[[^\]]*\]|{_NUMBER}))?\s*(.*?)\s*$")


def _value(text: str) -> Any:
    return json.loads(text.lstrip("+"))


def commands(short: str) -> list[Command]:
    """'L=145±0.4 cm; n=3 => 2*pi*sqrt(L/g_0)' as the commands that CGRM takes.

    Quantities go before the first '=>' and each '=>' starts one eval. '=>fig' starts a figure.
    """
    first, *rest = re.split(r"=>", short)
    out: list[Command] = []
    for part in filter(str.strip, first.split(";")):
        found = _ASSERT.match(part)
        if not found:
            raise ValueError(f"Not a quantity: {part!r}")
        name, value, err, unit = found.groups()
        command: Command = {"op": "assert", "s": name, "r": "v", "o": _value(value)}
        if err:
            command["err"] = _value(err)
        if unit:
            command["unit"] = unit
        out.append(command)
    for part in rest:
        op, code = ("figure", part[3:]) if part.startswith("fig") else ("eval", part)
        out.append({"op": op, "code": code.strip()})
    return out


class Engine:
    """Runs CGRM's own engine in Node, see engine.mjs."""

    def __init__(self, cgrm_repo: Path) -> None:
        self.repo = cgrm_repo

    def _lines(self, items: Iterable[Any]) -> list[Any]:
        text = "\n".join(json.dumps(item) for item in items)
        done = subprocess.run(["node", str(HERE / "engine.mjs"), "--cgrm-repo", str(self.repo)],
                              input=text, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise SystemExit(done.stderr)
        return [json.loads(line) for line in done.stdout.splitlines()]

    def run(self, groups: list[list[Command]]) -> list[list[dict[str, Any]]]:
        """The results of each group of commands. Each group starts with an empty engine. Figures are left out."""
        return self._lines([[c for c in group if c["op"] != "figure"] for group in groups])

    def prompts(self, questions: list[str]) -> list[str]:
        """The instructions that `cgrm proxy` sends before each question."""
        return self._lines(questions)


def rss(f: Callable[..., float], *measured: tuple[float, float]) -> tuple[float, float]:
    """f at the measured values, and its uncertainty from central differences: independent of CGRM's own method."""
    values = [v for v, _ in measured]
    total = 0.0
    for k, (v, e) in enumerate(measured):
        if e:
            h = abs(e) * 1e-3
            up, down = [*values], [*values]
            up[k], down[k] = v + h, v - h
            total += ((f(*up) - f(*down)) / (2 * h) * e) ** 2
    return f(*values), math.sqrt(total)


def bent(f: Callable[..., float], *measured: tuple[float, float]) -> float:
    """The standard deviation of f over the normal distributions of its inputs, for a formula that bends within their errors."""
    points, weights = np.polynomial.hermite_e.hermegauss(9)
    weights = weights / weights.sum()
    results, shares = [], []
    for picks in itertools.product(range(9), repeat=len(measured)):
        results.append(f(*(v + e * points[k] for (v, e), k in zip(measured, picks))))
        shares.append(math.prod(weights[k] for k in picks))
    mean = np.dot(shares, results)
    return float(math.sqrt(np.dot(shares, (np.array(results) - mean) ** 2)))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def exact(question: str) -> str:
    """The question without the differences that nobody would call another question."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", question)).strip().lower()


_CHEMICAL = re.compile(r"\b(?=[A-Za-z()]*[a-z\d])(?:[A-Z][a-z]?\d*|\([A-Za-z\d]+\)\d*){2,}(?![a-z])|\b[A-Z][a-z]?\d+\b")
_UNIT = re.compile(r"(?<=#)\s*(?:°\s?[CF]|[pnuµμmcdkMG]?(?:mol|ohm|Hz|Pa|eV|m|g|s|A|K|N|J|W|C|V|F|T|L|h|Ω)\b|atm|bar|min)"
                   r"(?:\s?[/*·^]\s?[A-Za-z²³]+\d*|[²³]|\^-?\d)*")


def wording(question: str) -> str:
    """What stays of a question when its data change: numbers, units after a number and formulas become marks."""
    text = unicodedata.normalize("NFC", question)
    text = re.sub(r"0x[0-9a-fA-F]+", "#", text)
    text = _CHEMICAL.sub("@", text)
    text = re.sub(r"[-−]?\d+(?:[.,]\d+)*(?:[eE][-+]?\d+)?", "#", text)
    text = _UNIT.sub("", text)
    text = re.sub(r"#(?:\s*(?:±|\+/-)\s*#)", "#", text)
    text = re.sub(r"#(?:\s*[,;]\s*(?:(?:and|y)\s+)?#|\s+(?:and|y)\s+#)+", "#", text)
    text = re.sub(r"[^\w#@]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def shingles(question: str, size: int = 3) -> set[tuple[str, ...]]:
    words = wording(question).split()
    return {tuple(words[k:k + size]) for k in range(max(1, len(words) - size + 1))}


def likeness(a: set[Any], b: set[Any]) -> float:
    """How much of the shorter wording is inside the other one, from 0 to 1."""
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0
