pip install -q numpy
python v3/backpacks/test_lab.py --lab ../CGRM-Lab 2>&1 | tr '\r' '\n' | tail -30
(cd v3/backpacks/runner && CGRM_LAB=$GITHUB_WORKSPACE/CGRM-Lab cargo build --release --locked 2>&1 | tail -2)
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q transformers peft trl datasets accelerate bitsandbytes
python v3/train.py --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --no-4bit --max-steps 2 --batch-size 1 --grad-accum 1 --output /tmp/tiny 2>&1 | grep -v "Map\|it/s\|Generating" | tail -40
python - <<'P'
import json,glob
from transformers import AutoTokenizer
for m in ("Qwen/Qwen2.5-Coder-7B-Instruct",):
    t=AutoTokenizer.from_pretrained(m)
    for f in ("v3/train.jsonl","v3/backpacks/train.jsonl"):
        n=sorted(len(t.apply_chat_template(json.loads(l)["messages"],tokenize=False)) and len(t(t.apply_chat_template(json.loads(l)["messages"],tokenize=False))["input_ids"]) for l in open(f))
        print(m,f,"tokens: half under",n[len(n)//2],"90% under",n[int(.9*len(n))],"longest",n[-1],"total",sum(n))
P
