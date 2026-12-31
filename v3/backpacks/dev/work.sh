pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q transformers peft datasets accelerate bitsandbytes
python v3/train.py --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --no-4bit --max-steps 2 --output /tmp/tiny 2>&1 | tail -20
python - <<'P'
import sys; sys.path.insert(0,"v3")
from pathlib import Path
import train as T
from transformers import AutoTokenizer
for m in ("Qwen/Qwen2.5-Coder-7B-Instruct","Qwen/Qwen3.5-9B","Qwen/Qwen3-4B"):
    t=AutoTokenizer.from_pretrained(m)
    d=T.load(t,[T.HERE,T.HERE/"backpacks"],"train")
    n=[len(r) for r in d["input_ids"]]
    print(m,"rows",len(d),"tokens",sum(n),"longest",max(n))
    x=[r for r in d if any("goal" in t.decode([a for a,b in zip(r["input_ids"],r["labels"]) if b==-100]) for _ in [0])][:1]
    for r in x+[d[5000]]:
        out=[];cur=None
        for i,l in zip(r["input_ids"],r["labels"]):
            k=l!=-100
            if k!=cur: out.append([k,[]]);cur=k
            out[-1][1].append(i)
        for k,ids in out: print("  LEARN" if k else "  read ",repr(t.decode(ids))[-260:])
P
