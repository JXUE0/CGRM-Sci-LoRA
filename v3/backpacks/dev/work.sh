pip install -q numpy
python v3/backpacks/make_test.py | head -2
git diff --stat
python v3/backpacks/test_lab.py --lab ../CGRM-Lab 2>&1 | tail -3
for f in v3/backpacks/results/*.jsonl; do m=$(basename $f .jsonl); python v3/backpacks/evaluate.py --model $m --again > v3/backpacks/results/$m.txt 2>/dev/null; cat v3/backpacks/results/$m.txt; done
