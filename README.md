# Neural Networks

Neural networks built from scratch in Python, starting with logic gates and working up to a CNN.

Autograd engine based on Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).

## Logic Gates NN

- `mods.py`: the autograd engine (`Value`) and the `neuron`, `Layer` and `MLP` classes
- `XOR_nn.py`: trains a small network to learn XOR
- `AND_nn.py`: the same network, trained on AND

To run (needs `numpy`):

```
python "Logic Gates NN/XOR_nn.py"
python "Logic Gates NN/AND_nn.py"
```

## Digits NN

Reads an 8x8 image of a handwritten digit and says which digit it is. It gets about 97% right on 360 images it never trained on.

<img src="Digits%20NN/output.png" width="420" alt="Output of one run: 350 of 360 unseen images correct, with accuracy for each digit">

- `mods.py`: the same engine, extended with `exp`, `log`, division, softmax and cross-entropy loss
- `digits.py`: loads the data, trains the network and tests it on the unseen images

The network has 64 inputs (one per pixel), 32 hidden `tanh` neurons and 10 outputs (one score per digit), which makes 2,410 parameters. It trains for 1,000 steps on random batches of 32 images.

The data is scikit-learn's [digits dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#digits-dataset): 1,797 images, shuffled and split into 1,437 for training and 360 for testing. The shuffle and the starting weights are random, so the score changes a little each run. Three runs gave 350, 349 and 350 out of 360.

To run (needs `numpy` and `scikit-learn`, and takes about 40 minutes because the engine works on one number at a time):

```
python "Digits NN/digits.py"
```

## Next

- CNN on the same 8x8 digits
- NumPy version with matrix backprop
