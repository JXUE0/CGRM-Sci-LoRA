pip install -q numpy
cd v3/backpacks
python - <<'P'
import random, collections, json
import make_train as M
from lab import *
rng=random.Random(M.SEED); taken={M.exact(r["question"]) for r in M.read_jsonl(M.HERE/"test.jsonl")}
items=[i for i in M.draw(rng,taken)]
b=[i for i in items if "before" in i]
print("--- mistakes that an engine accepts")
for i,a in zip(b,run(b,["all"]*len(b),[[i["before"],i["commands"]] for i in b])):
    if all(r["ok"] for r in a["results"][0]):
        print(compact(i["before"][0])[:500]); print("   ->",compact(a["results"][0][0])[:300]); print("   right:",compact(a["results"][1][-1])[:300])
s=[i for i in items if i["answer"]["pack"]=="solid"]
low=collections.Counter()
for i,a in zip(s,run(s,["all"]*len(s),[[i["commands"]] for i in s])):
    r=a["results"][0][0]
    if r["ok"]:
        low["under" if r["volume"]["value"]<i["answer"]["volume_cm3"] else "over"]+=1
        if r.get("warnings") and not i.get("warns"): print("--- warning",i["question"],r["warnings"],r["volume"],i["answer"]["volume_cm3"])
print("volume",low)
# How far a plain block is from its size, and what the engine says about it.
req=[]
for size in ([30,16,84],[100,2,100],[100,1,100],[200,5,5],[10,10,10],[87,45,13],[300,3,20]):
    for res in (None,256):
        req.append((size,res,{"op":"model3d","material":"pla","root":{"op":"box","size":size},**({"resolution":res} if res else {})}))
for h in (20,40,65,100):
    for r in (5,10,22): req.append((("cone",r,h),None,{"op":"model3d","material":"pla","root":{"op":"cone","radius_bottom":r,"radius_top":0,"height":h}}))
for (size,res,c),a in zip(req,ask({"prompt":"x","packs":"all","rounds":[[c]]} for *_,c in req)):
    r=a["results"][0][0]
    if size[0]=="cone": true=3.14159265358979*size[1]**2*size[2]/3000
    else: true=size[0]*size[1]*size[2]/1000
    print(size,"resolution",res, "ok" if r["ok"] else r["error"][:80], r.get("size_mm"), r.get("volume",{}).get("value"),"true",round(true,3), f'{100*(r["volume"]["value"]/true-1):+.2f}%' if r["ok"] else "", r.get("warnings"))
P
cd ../..; for f in v3/backpacks/results/*.jsonl; do m=$(basename $f .jsonl); python v3/backpacks/evaluate.py --model $m --again > v3/backpacks/results/$m.txt 2>/dev/null; cat v3/backpacks/results/$m.txt; done
