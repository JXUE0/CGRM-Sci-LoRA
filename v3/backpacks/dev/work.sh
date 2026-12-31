pip install -q numpy
cd v3/backpacks
timeout 1500 python - <<'P'
import random, collections, json, time
import make_train as M, logic_topics as L, other_topics as O
from lab import *
t0=time.time(); total=collections.Counter(); bad=collections.defaultdict(list); worst=collections.defaultdict(list)
for f in ("arguments","liars","formulas","puzzles","puzzles, numbers","puzzles, timetables","rules","routes","orders","theories","programs"):
    make,n=L.FAMILIES[f]; L.FAMILIES[f]=(make,n*3)
O.FAMILIES["pictures"]=(O.pictures,250)
for seed in range(100,112):
    if time.time()-t0>1200: break
    rng=random.Random(seed)
    try: items=M.draw(rng,set())
    except SystemExit as e: print(e); continue
    items=[i for i in items]
    for i in items: i.pop("before",None)
    for i,a in zip(items,run(items,["all" if "picture" not in i else ["picture"] for i in items],[[*i.get("tries",[]),i["commands"]] for i in items])):
        total[i["group"]]+=1
        w=M.wrong_answer(i,a); r=a["results"][-1][-1]
        if r.get("warnings") and not i.get("warns"): total["warned "+i["group"]]+=1
        if w: bad[i["group"]].append((w,i["question"],compact(i["commands"])[:500],compact(r)[:500]))
    print(seed,len(items),round(time.time()-t0),{k:len(v) for k,v in bad.items()},flush=True)
print(dict(total))
for k,v in bad.items():
    print("===",k,len(v))
    for x in v[:7]: print("\n   ".join(str(y) for y in x))
P
