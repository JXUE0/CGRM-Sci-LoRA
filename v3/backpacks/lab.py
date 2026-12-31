"""The turns of CGRM-Lab, held by the runner, which has Lab's own code and the engines. See runner/src/main.rs."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np

HERE = Path(__file__).resolve().parent
LATER = "(later)"  # the answer of a script that has none, as in runner/src/llm_client.rs


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def tagged(commands: list[dict]) -> str:
    return f"<cgrm>{compact(commands)}</cgrm>"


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
    return [json.loads(line) for line in done.stdout.splitlines()]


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


def request(item: dict, packs: Any = None, script: list | None = None, last: Any = None) -> dict:
    """The request for a question of the test or of the data. `script` has the replies of the model, or its commands."""
    out = {"prompt": item["question"], "packs": packs, "script": [tagged(s) if isinstance(s, list) and all(isinstance(c, dict) for c in s) else s for s in script or []], "last": last}
    if item.get("picture"):
        out["picture"] = picture(item["picture"])
    return out


def turns(requests: list[dict]) -> list[dict]:
    """`ask`, for requests that can't fail."""
    answers = ask(requests)
    for r, a in zip(requests, answers):
        if "failed" in a:
            raise ValueError(f"{r['prompt']}: {a['failed']}")
    return answers


def packs_for(items: list[dict]) -> list[tuple[Any, list[str]]]:
    """The backpacks of each question: those that Lab chooses and the one that it needs. Also what Lab chose."""
    out = []
    for item, a in zip(items, turns([request({"question": i["question"]}) for i in items])):
        # A picture is read before the model is asked, so no backpack has to be offered for it.
        need = {item["answer"].get("pack"), *item["answer"].get("also", [])} - {None, "picture"}
        out.append(("all" if item.get("packs") == "all" else sorted({*a["chosen"], *need}), a["chosen"]))
    return out


def ran(answer: dict) -> list[tuple[dict, dict]]:
    """Each command that the engines were given, with its result. The reading of a picture isn't the model's."""
    return [(c, r) for turn in answer["rounds"] if turn["round"] for c, r in zip(turn["commands"], turn["results"]) if turn["commands"]]


def try_programs(items: list[dict], answers: list[dict]) -> None:
    """Tries the conditions of each program with a faulty one, see `broken_program` in the test."""
    trials = []
    for item, answer in zip(items, answers):
        written = [c for c, _ in ran(answer) if c.get("op") == "hoare"]
        if written and "broken_program" in item["answer"]:
            trials.append((answer, request({"question": "x"}, ["logic"], [[{**written[-1], "program": item["answer"]["broken_program"]}]])))
    for (answer, _), tried in zip(trials, turns([t[1] for t in trials])):
        answer["broken"] = ran(tried)[0][1].get("verdict")


def run(items: list[dict], packs: list, scripts: list[list]) -> list[dict]:
    """The turn of each question when the model writes a script."""
    answers = turns([request(i, p, s) for i, p, s in zip(items, packs, scripts)])
    try_programs(items, answers)
    return answers
