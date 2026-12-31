pip install -q numpy
cd v3/backpacks
python make_test.py | head -3
time python make_train.py
cd ../..
python v3/check_overlap.py -v | head -150
