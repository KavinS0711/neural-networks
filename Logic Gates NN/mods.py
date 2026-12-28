import math, random
import numpy as np


class Value:

    def __init__(self, data, parent = set(), label = ''):
        self.data = data
        self.parent = parent
        self.label = label

    def __add__(self, other):
        other = Value(other) if not isinstance(other, Value) else other
        out = Value(self.data + other.data, (self, other))
        return out

    def __radd__(self,other):
        return self+other

    def __mul__(self,other):
        other = Value(other) if not isinstance(other, Value) else other
        out = Value(self.data * other.data, (self,other))
        return out

    def __rmul__(self,other):
        return self*other

    def __sub__(self, other):
        return self + (-1*other)

    def __rsub__(self, other):
        return other + (-1*self)

    def __pow__(self, other):
        out = Value(self.data**other, (self, ))
        return out

    def tanh(self):
        x = self.data
        y = math.tanh(x)
        out = Value(y, (self, ))
        return out
