"""Serve a model, with or without an adapter, so that evaluate.mjs and backpacks/evaluate.py can ask it questions.

    python v3/serve.py --model Qwen/Qwen2.5-Coder-7B-Instruct --adapter out/cgrm-sci-lora-v3 --port 8000

It answers one question at a time at http://localhost:8000/v1/chat/completions, only to this computer.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--adapter", help="folder or Hugging Face name")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            inputs = tokenizer.apply_chat_template(body["messages"], add_generation_prompt=True, enable_thinking=False,
                                                   return_tensors="pt", return_dict=True).to(device)
            # CGRM-Lab asks for a little chance after a mistake, so that the model doesn't repeat it.
            warmth = body.get("temperature") or 0
            chance = {"do_sample": True, "temperature": warmth} if warmth else {"do_sample": False}
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=body.get("max_tokens", 700), **chance)
            asked = inputs["input_ids"].shape[1]
            text = tokenizer.decode(out[0][asked:], skip_special_tokens=True)
            usage = {"prompt_tokens": asked, "completion_tokens": len(out[0]) - asked, "total_tokens": len(out[0])}
            reply = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}], "usage": usage}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_: object) -> None:
            pass

    print(f"Ready at http://localhost:{args.port}/v1", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
