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
