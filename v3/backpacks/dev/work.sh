cd v3
cp backpacks/test.jsonl /tmp/oldtest.jsonl
time python backpacks/make_test.py | tail -3
cmp backpacks/test.jsonl /tmp/oldtest.jsonl && echo "same test"
time python backpacks/make_train.py
python check_overlap.py | head -9
time python backpacks/test_lab.py --cgrm-repo ../../CGRM 2>/dev/null | tail -30
