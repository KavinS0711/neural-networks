from mods import *
from sklearn.datasets import load_digits
random.seed(42)

digits = load_digits()
xs = digits.data/16
ys = digits.target
pairs = list(zip(xs,ys))
random.shuffle(pairs)

train_pairs = pairs[:1437]
test_pairs = pairs[1437:]

nn = MLP(64, [32, 10])
