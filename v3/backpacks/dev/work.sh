pip install -q numpy
cd v3/backpacks
python make_test.py
python - <<'P'
import json
from test_questions import ITEMS
from lab import *
its=[i for i in ITEMS if i["group"] in("pictures","explaining")]
for i,a in zip(its,ask(request(i,[i["answer"]["pack"]],[i["commands"]]) for i in its)):
    print(i["question"]); print("   ",compact(a["results"][0][-1])[:900])
P
