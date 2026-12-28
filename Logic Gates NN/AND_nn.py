from mods import *


if __name__ == "__main__":
    xs = [
        [0,0],
        [0,1],
        [1,0],
        [1,1]
    ]

    ys = [-1,-1,-1,1]
    nn = MLP(2,[3,3,1])

    for run_count in range(1,1001):
        ypred = [nn(x) for x in xs]
        loss = sum((yout-ygt)**2 for ygt, yout in zip(ys,ypred))

        for i in nn.parameters():
            i.grad = 0.0

        loss.backprop()

        for i in nn.parameters():
            i.data -= 0.1 * i.grad

        print(run_count, loss.data)





    correct = sum((p.data > 0) == (t > 0) for p, t in zip(ypred, ys))

    print()
    print("=" * 44)
    print("  AND NEURAL NETWORK, BUILT FROM SCRATCH")
    print("  no PyTorch, no TensorFlow, just Python")
    print("  no vibecoding, written by hand")
    print("=" * 44)
    print(f"  Parameters : {len(nn.parameters())}")
    print(f"  Steps      : {run_count}")
    print(f"  Final loss : {loss.data:.6f}")
    print("-" * 44)
    print("  Input     Target    Prediction")
    for x, t, p in zip(xs, ys, ypred):
        print(f"  {x}    {t:>4}      {p.data:>8.4f}")
    print("-" * 44)
    print(f"  {correct}/{len(xs)} correct")
    print("=" * 44)