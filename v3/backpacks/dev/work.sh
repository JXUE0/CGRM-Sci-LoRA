pip install -q numpy
cd v3/backpacks
python make_train.py
sha256sum train.jsonl valid.jsonl stats.json
python make_train.py > /dev/null
sha256sum train.jsonl valid.jsonl stats.json
cd ../..
python v3/check_overlap.py | head -8
