pip install -q numpy
cd v3/backpacks
time python make_train.py
cd ../..
python v3/check_overlap.py | head -20
