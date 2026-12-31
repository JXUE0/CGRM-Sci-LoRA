"""Checks that lab.py talks as CGRM-Lab does, and that evaluate.py takes a model that is always right as right.

    python v3/backpacks/test_lab.py --lab ../CGRM-Lab
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import lab

READ = [('<cgrm>[{"op":"eval"}]</cgrm>', [{"op": "eval"}]), ('<cgrm>{"op":"eval"}</cgrm>', [{"op": "eval"}]), ('Sure: [{"op":"eval"}]', [{"op": "eval"}]), ("<cgrm>[]</cgrm>", []),
        ('<cgrm>```json\n[{"op":"eval"}]\n```</cgrm>', [{"op": "eval"}]), ("It is a [note].", None), ("Hello!", None)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", type=Path, default=lab.HERE.parents[2] / "CGRM-Lab")
    source = (ap.parse_args().lab / "src/orchestrator.rs").read_text(encoding="utf-8")
    for text in (lab.DONE, lab.CORRECT, lab.GIVE_UP, lab.NOTHING):
        assert text.replace("{}", "{res_json}").replace("\n", "\\n") in source, f"Lab doesn't write this any more: {text}"
    assert re.search(rf"MAX_TOOL_ROUNDS: usize = {lab.ROUNDS};", source), "Lab has another number of rounds."
    for text, commands in READ:
        assert lab.read_commands(text) == commands, text
    assert lab.first_block("<cgrm>[1]</cgrm> <res>[2]</res> <cgrm>[3]</cgrm>") == "<cgrm>[1]</cgrm>"
    for broken in ('<cgrm>[{"op":"eval"</cgrm>', "<cgrm></cgrm>"):
        try:
            lab.read_commands(broken)
        except lab.Unreadable:
            continue
        raise AssertionError(broken)

    items = {i["question"]: i for i in map(json.loads, (lab.HERE / "test.jsonl").read_text(encoding="utf-8").splitlines())}

    class Knows(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = json.dumps({"choices": [{"message": {"content": lab.tagged(items[body["messages"][1]["content"]]["commands"])}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Knows)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "replies.jsonl"
        subprocess.run([sys.executable, str(lab.HERE / "evaluate.py"), "--url", f"http://127.0.0.1:{server.server_port}/v1", "--model", "knows", "--parallel", "4", "--out", str(out)], check=True)
        for e in map(json.loads, out.read_text(encoding="utf-8").splitlines()):
            # It repeats its commands where words are asked for, and that has to be wrong.
            assert e["verdict"] == ("words" if e["group"] == "explaining" else "right"), e


if __name__ == "__main__":
    main()
