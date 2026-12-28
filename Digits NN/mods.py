import math, random
import numpy as np


class Value:

    def __init__(self, data, parent = set(), label = ''):
        self.data = data
        self.grad = 0.0
        self.backward = lambda : None
        self.parent = parent
        self.label = label

    def __add__(self, other):
        other = Value(other) if not isinstance(other, Value) else other
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out.backward = _backward
        return out

    def __radd__(self,other):
        return self+other

    def __mul__(self,other):
        other = Value(other) if not isinstance(other, Value) else other
        out = Value(self.data * other.data, (self,other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.backward = _backward
        return out

    def __rmul__(self,other):
        return self*other

    def __sub__(self, other):
        return self + (-1*other)

    def __rsub__(self, other):
        return other + (-1*self)

    def __pow__(self, other):
        out = Value(self.data**other, (self, ))
        def _backward():
            self.grad += other * self.data**(other-1) * out.grad
        out.backward = _backward
        return out

    def tanh(self):
        x = self.data
        y = math.tanh(x)
        out = Value(y, (self, ))
        def _backward():
            self.grad += (1-y**2) * out.grad
        out.backward = _backward
        return out

    def exp(self):
        x = self.data
        y = math.exp(x)
        out = Value(y, (self, ))
        def _backward():
            self.grad += y * out.grad
        out.backward = _backward
        return out

    def __truediv__(self, other):
        return self * (other**-1)

    def log(self):
        x = self.data
        y = math.log(x)
        out = Value(y, (self, ))
        def _backward():
            self.grad += out.grad / x
        out.backward = _backward
        return out


    def backprop(self):
        visited = set()
        topo = []
        def build_topo(ele):
            if ele not in visited:
                visited.add(ele)
                for i in ele.parent:
                    build_topo(i)
                topo.append(ele)
        build_topo(self)

        self.grad = 1.0
        for i in topo[::-1]:
            i.backward()


class neuron:

    def __init__(self, nin, istanh = True):
        self.w = [Value(random.uniform(-1,1)/math.sqrt(nin)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))
        self.istanh = istanh

    def __call__(self, inp):
        x = sum((a*b for a,b in zip(self.w,inp)), self.b)
        out = x.tanh() if self.istanh else x
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout, istanh=True):
        self.neurons = [neuron(nin, istanh) for _ in range(nout)]
        self.istanh = istanh

    def __call__(self, inp):
        out = self.neurons[0](inp) if len(self.neurons) == 1 else [n(inp) for n in self.neurons]
        return out

    def parameters(self):
        return [p for x in self.neurons for p in x.parameters()]

class MLP:
    def __init__(self, nin, nout):
        l = [nin] + nout
        layer_comp = [(l[i],l[i+1]) for i in range(len(nout))]
        self.layers = [Layer(layer_comp[i][0],layer_comp[i][1], (i != len(layer_comp) - 1)) for i in range(len(layer_comp))]

    def __call__(self, inp):
        for i in self.layers:
            inp = i(inp)
        return inp

    def parameters(self):
        return [p for x in self.layers for p in x.parameters()]


def softmax(scores):
    m = max([score.data for score in scores])
    scores = [x - m for x in scores]
    es = [x.exp() for x in scores]
    sumes = sum(es)
    out = [i/sumes for i in es]
    return out

def cross_entropy(scores, ygt):
    ypred = softmax(scores)
    p = ypred[ygt]
    loss = -1*p.log()
    return loss
