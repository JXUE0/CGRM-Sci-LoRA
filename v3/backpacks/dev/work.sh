python - <<'P'
import json, glob, re
from collections import defaultdict
from pathlib import Path
here = Path("v3/backpacks/results"); some = defaultdict(list)
for f in glob.glob(str(here / "parts/*.jsonl")):
    some[re.sub(r"\.\d$", "", Path(f).stem)] += [json.loads(l) for l in open(f)]
for name, rows in some.items():
    print(name, len(rows))
    if len(rows) in (134, 160):
        (here / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(rows, key=lambda r: r["id"])))
P
for f in v3/backpacks/results/*.jsonl; do
  name=$(basename $f .jsonl); cp $f /tmp/before.jsonl
  case $name in *-calculations) more="--calculations --cgrm-repo ../CGRM";; *) more="";; esac
  python v3/backpacks/evaluate.py --model ${name%-calculations} --out $f --again $more 2>/dev/null > v3/backpacks/results/$name.txt
  python - $f <<'P'
import json, sys
a, b = ({r["id"]: r["verdict"] for r in map(json.loads, open(p))} for p in ("/tmp/before.jsonl", sys.argv[1]))
print(sys.argv[1], sum(v == "right" for v in a.values()), "->", sum(v == "right" for v in b.values()), "of", len(b), {k: (a[k], b[k]) for k in a if a[k] != b.get(k)})
P
done
cd v3 && python backpacks/make_train.py | tail -1 | cut -c1-200 && git diff --stat -- backpacks/train.jsonl backpacks/valid.jsonl backpacks/stats.json
