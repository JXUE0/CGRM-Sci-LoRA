cd v3

time python backpacks/make_test.py
time python backpacks/test_lab.py
rm -f backpacks/train.jsonl; time python backpacks/make_train.py
python check_overlap.py | head -9
