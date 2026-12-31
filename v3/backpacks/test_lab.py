"""Checks that evaluate.py takes a model that is always right as right, and that saved replies are graded the same again.

    python v3/backpacks/test_lab.py --cgrm-repo ../CGRM
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import lab


def main() -> None:
    check(lab.HERE / "test.jsonl", [])
    # The questions that are only about numbers have another grader.
    check(lab.HERE.parent / "test.jsonl", ["--calculations", *sys.argv[1:]])


def check(test: Path, options: list[str]) -> None:
    items = {i["question"]: i for i in map(json.loads, test.read_text(encoding="utf-8").splitlines())}

    class Knows(BaseHTTPRequestHandler):
        """Writes the right commands, says that nothing is missing when Lab asks again, and answers in words that say nothing."""

        def log_message(self, *_: object) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
            question = next(m["content"] for m in messages if m["role"] == "user").split("\n\n<picture>")[0]
            last = messages[-1]["content"]
            commands = [] if "write only <cgrm>[]</cgrm>" in last else items[question]["commands"]
            words = messages[0]["role"] != "system" or "Do NOT emit" in last
            reply = json.dumps({"choices": [{"message": {"content": "Done." if words else lab.tagged(commands)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Knows)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "replies.jsonl"
        command = [sys.executable, str(lab.HERE / "evaluate.py"), "--model", "knows", "--parallel", "4", "--out", str(out), *options]
        subprocess.run([*command, "--url", f"http://127.0.0.1:{server.server_port}/v1"], check=True)
        first = out.read_text(encoding="utf-8")
        for e in map(json.loads, first.splitlines()):
            # Its words are never an answer.
            assert e["verdict"] == ("words" if e["group"] in ("explaining", "pictures") else "right"), e
        server.shutdown()
        subprocess.run([*command, "--again"], check=True, stdout=subprocess.DEVNULL)
        again = out.read_text(encoding="utf-8")
        assert [json.loads(x)["verdict"] for x in again.splitlines()] == [json.loads(x)["verdict"] for x in first.splitlines()]


if __name__ == "__main__":
    main()
