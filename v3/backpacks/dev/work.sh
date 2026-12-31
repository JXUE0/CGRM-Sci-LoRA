cd v3
rm -f backpacks/train.jsonl; time python backpacks/make_train.py
python check_overlap.py | head -9
sha256sum backpacks/*.jsonl *.jsonl
time python backpacks/test_lab.py 2>/dev/null | tail -4
pip install -q transformers jinja2 torch --extra-index-url https://download.pytorch.org/whl/cpu datasets peft 2>&1 | tail -2
python - <<'P'
import sys
from pathlib import Path
from transformers import AutoTokenizer
import train
for name in ("Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen3-4B", "Qwen/Qwen3.5-9B"):
    t = AutoTokenizer.from_pretrained(name)
    for folder in (Path("."), Path("backpacks")):
        d = train.load(t, [folder], "train")
        n = sorted(map(len, d["input_ids"]))
        print(name, folder, len(d), "rows", sum(n), "tokens, longest", n[-5:], "half under", n[len(n) // 2], "learned", sum(x != -100 for l in d["labels"] for x in l), flush=True)
P
