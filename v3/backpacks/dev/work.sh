cd v3/backpacks
for f in ../train.jsonl; do :; done
python - <<'P'
import json, os, subprocess
def ask(rs):
    d = subprocess.run([os.environ["RUNNER_BIN"]], input="\n".join(map(json.dumps, rs)), capture_output=True, text=True)
    print(d.stderr[-2000:])
    return [json.loads(l) for l in d.stdout.splitlines()]
qs = [{"prompt": "Play C4 and E4 on a guitar, one beat each at 120 bpm", "script": ['<cgrm>[{"op":"audio","title":"Two notes","bpm":120,"engine":"karplus","pattern":"C4:1 E4:1"}]</cgrm>']},
      {"prompt": "What does a steel ball of 20 mm weigh in 3D?", "script": ['<cgrm>[{"op":"solid","title":"Ball","material":"steel_304","root":{"op":"sphere","diameter":20}}]</cgrm>']},
      {"prompt": "Draw a red circle on black", "script": ['<cgrm>[{"op":"canvas","code":"m=circle(x,y,0,0,0.5); r=m; g=0; b=0"}]</cgrm>']},
      {"prompt": "What is 3 m times 4 m?", "packs": "all", "script": ['<cgrm>[{"op":"eval","code":"3*4"}]</cgrm>']},
      {"prompt": "Is it always true that p or not p?", "script": ['<cgrm>[{"op":"tautology","formula":"p || !p"}]</cgrm>']}]
for r in ask(qs):
    print("=" * 100); print(r.get("chosen"), r.get("log"), r.get("failed"))
    for m in r.get("messages", []):
        print("---", m["role"]); print(m["content"])
P
