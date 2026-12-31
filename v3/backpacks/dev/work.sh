cd v3
rm -f backpacks/train.jsonl; time python backpacks/make_train.py
python check_overlap.py | head -9
python - <<'P'
import sys; sys.path.insert(0, "backpacks")
from lab import turns, request, ran
for h, r in [(21, 9), (21, 10), (23, 15), (12, 9), (10, 8), (17, 9), (25, 9)]:
    c = {"op": "solid", "parts": [{"name": "slab", "material": "brass", "root": {"op": "box", "size": [42, h, 42]}}, {"name": "ball", "material": "oak_wood", "root": {"op": "sphere", "diameter": 2 * r, "translate": [0, h / 2 + r, 0]}}]}
    x = ran(turns([request({"question": "x"}, ["solid"], [[c]])])[0])[0][1]
    print(h, r, x["contacts"], x["pieces"], x["warnings"])
P
