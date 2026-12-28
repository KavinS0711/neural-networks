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


# Training
for run_count in range(1,201):
    batch = random.sample(train_pairs,32)
    losses = [cross_entropy(nn(i[0]), i[1]) for i in batch]
    loss = sum(losses)/32
    
    for i in nn.parameters():
        i.grad = 0.0
    loss.backprop()
    for i in nn.parameters():   
        i.data -= 0.1 * i.grad
    print(run_count, loss.data)
