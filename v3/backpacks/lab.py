"""The conversation of CGRM-Lab with a model, and the runner that has Lab's instructions and the engines."""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np

HERE = Path(__file__).resolve().parent
ROUNDS = 3

# What Lab writes after the commands, from src/orchestrator.rs. test_lab.py looks for each piece there.
DONE = ("Results of the CGRM engine:\n<res>{}</res>\nNow write your clear, well-structured scientific answer in the SAME language as the user's question "
        "(theory, equations, steps or schematics if requested) using ONLY the numbers, units and verdicts above. Do NOT emit <cgrm> or <res> tags.")
CORRECT = "<res>{}</res>\nOne or more commands returned ok=false. Emit a corrected <cgrm>[...]</cgrm> JSON array and STOP."
GIVE_UP = "<res>{}</res>\nThe last round returned an error (ok=false). Report the error honestly and do NOT invent the missing results."
NOTHING = "No tool commands were needed. Please write your concise final answer directly."


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def after(results: list[dict], round_: int = 1) -> str:
    """What the model reads after its commands."""
    text = DONE if all(r["ok"] for r in results) else CORRECT if round_ < ROUNDS else GIVE_UP
    return text.replace("{}", compact(results))


def tagged(commands: list[dict]) -> str:
    return f"<cgrm>{compact(commands)}</cgrm>"


class Unreadable(ValueError):
    pass


def first_block(text: str) -> str:
    """Lab stops the model at the end of its first block of commands."""
    before, end, _ = text.partition("</cgrm>")
    return before + end


def read_commands(text: str) -> list | None:
    """The commands of a reply, as Lab reads them. None when it has none."""
    blocks = [b.strip() for b in re.findall(r"<cgrm>(.*?)(?:</cgrm>|$)", text, re.S)]
    if "<cgrm>" not in text:
        # Lab also takes a list of commands without its tags.
        found = re.search(r"\[.*\]", text, re.S)
        try:
            listed = json.loads(found[0]) if found else None
        except json.JSONDecodeError:
            return None
        return listed if listed and all(isinstance(c, dict) and "op" in c for c in listed) else None
    if not any(blocks):
        raise Unreadable("an empty block")
    out = []
    for block in filter(None, blocks):
        block = re.sub(r"^```(?:json)?|```$", "", block).strip()
        for piece in (block, block[block.find("["):block.rfind("]") + 1]):
            try:
                read = json.loads(piece)
                break
            except json.JSONDecodeError:
                pass
        else:
            raise Unreadable("invalid JSON")
        if not isinstance(read, (list, dict)):
            raise Unreadable("neither a list nor a command")
        out += read if isinstance(read, list) else [read]
    return out


def program() -> str:
    name = "backpack-runner" + (".exe" if os.name == "nt" else "")
    path = os.environ.get("RUNNER_BIN") or str(HERE / "runner/target/release" / name)
    if not Path(path).exists():
        raise SystemExit("The engines aren't built. In v3/backpacks/runner: cargo build --release, with CGRM-Lab next to this repository.")
    return path


def ask(requests: Iterable[dict]) -> list[dict]:
    """The runner's answer to each request, see runner/src/main.rs."""
    text = "\n".join(json.dumps(r) for r in requests)
    done = subprocess.run([program()], input=text, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(done.stderr)
    answers = [json.loads(line) for line in done.stdout.splitlines()]
    for a in answers:
        if "failed" in a:
            raise ValueError(a["failed"])
    return answers


# --- pictures ------------------------------------------------------------------------------------------------------------

def rgb(color: str) -> np.ndarray:
    return np.array([int(color[k:k + 2], 16) for k in (1, 3, 5)], float)


def picture(spec: dict, width: int = 320, height: int = 180) -> str:
    """Draws simple shapes in a PNG and gives its path. Places go in halves of the height from the center, y down."""
    n = 4  # points in each direction for smooth edges
    y, x = np.mgrid[0:height * n, 0:width * n]
    x, y = ((x + 0.5) / n - width / 2) / (height / 2), ((y + 0.5) / n - height / 2) / (height / 2)
    image = np.broadcast_to(rgb(spec["ground"]), (*x.shape, 3)).copy()
    for kind, cx, cy, size, color in spec["shapes"]:
        far = np.hypot(x - cx, y - cy)
        inside = {"circle": far <= size, "ring": abs(far - size) <= 0.08, "box": np.maximum(abs(x - cx), abs(y - cy)) <= size}[kind]
        image[inside] = rgb(color)
    small = image.reshape(height, n, width, n, 3).mean((1, 3)).round().astype(np.uint8)
    rows = b"".join(b"\0" + row.tobytes() for row in small)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    path = Path(tempfile.gettempdir()) / f"cgrm-{hashlib.sha256(png).hexdigest()[:16]}.png"
    path.write_bytes(png)
    return str(path)


def request(item: dict, packs: Any = None, rounds: list[list] | None = None) -> dict:
    """The request for a question of the test or of the data."""
    out = {"prompt": item["question"], "packs": packs, "look": True, "rounds": rounds or []}
    if item.get("picture"):
        out["picture"] = picture(item["picture"])
    return out


def packs_for(items: list[dict]) -> list[tuple[Any, list[str]]]:
    """The backpacks of each question: those that Lab chooses and the one that it needs. Also what Lab chose."""
    out = []
    for item, a in zip(items, ask(request(i) for i in items)):
        need = item["answer"].get("pack")
        out.append(("all" if item.get("packs") == "all" else sorted({*a["chosen"], *([need] if need else [])}), a["chosen"]))
    return out


def run(items: list[dict], packs: list, rounds: list[list]) -> list[dict]:
    """The engines' answers to what was written in each round. A program is also tried with a fault, see `broken_program`."""
    answers = ask(request(i, p, r) for i, p, r in zip(items, packs, rounds))
    trials = []
    for k, (item, all_) in enumerate(zip(items, rounds)):
        written = [c for c in (all_[-1] if all_ else []) if isinstance(c, dict) and c.get("op") == "hoare"]
        if written and "broken_program" in item["answer"]:
            trials.append((k, {**written[-1], "program": item["answer"]["broken_program"]}))
    for (k, _), a in zip(trials, ask(request(items[k], packs[k], [[c]]) for k, c in trials)):
        answers[k]["broken"] = a["results"][0][0].get("verdict")
    return answers
