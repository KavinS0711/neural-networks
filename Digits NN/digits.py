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
for run_count in range(1,1001):
    batch = random.sample(train_pairs,32)
    losses = [cross_entropy(nn(i[0]), i[1]) for i in batch]
    loss = sum(losses)/32
    
    for i in nn.parameters():
        i.grad = 0.0
    loss.backprop()
    for i in nn.parameters():   
        i.data -= 0.25 * i.grad
    print(run_count, loss.data)


# Testing
correct = [0] * 10
total = [0] * 10
for x, y in test_pairs:
    l = [score.data for score in nn(x)]
    guess = l.index(max(l))
    total[y] += 1
    if guess == y:
        correct[y] += 1

# Results
print()
print("=" * 44)
print("  HANDWRITTEN DIGIT RECOGNISER")
print("  built from scratch, no PyTorch")
print("=" * 44)
print("  Network    : 64 -> 32 -> 10")
print(f"  Parameters : {len(nn.parameters())}")
print(f"  Steps      : {run_count}")
print(f"  Final loss : {loss.data:.4f}")
print("-" * 44)
print("  Digit     Correct     Accuracy")
for d in range(10):
    score = f"{correct[d]}/{total[d]}"
    print(f"    {d}       {score:>7}      {100 * correct[d] / total[d]:5.1f}%")
print("-" * 44)
score = f"{sum(correct)}/{sum(total)}"
print(f"  TOTAL     {score:>7}      {100 * sum(correct) / sum(total):5.1f}%")
print("=" * 44)