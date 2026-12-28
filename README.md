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

## Next

- Handwritten digit classifier
- NumPy version with matrix backprop
- CNN
