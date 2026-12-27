import math


"""
a small scalar autograd engine

each Value stores:
    data: the result of an operation
    grad: derivative of the final output w.r.t. this value
    parents: previous values and their local derivatives

backward prop -> visit the graph in reverse topological order
and multiply local derivatives using the chain rule
"""


class Value:
    def __init__(self, data, parents=()):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        # d(a+b)/da = 1, d(a+b)/db = 1
        return Value(self.data + other.data, [(self, 1), (other, 1)])

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        # d(a*b)/da = b, d(a*b)/db = a
        return Value(
            self.data * other.data,
            [(self, other.data), (other, self.data)]
        )

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, n):
        # constant exponent only: d(a^n)/da = n*a^(n-1)
        local_grad = 0 if n == 0 else n * self.data**(n-1)
        return Value(self.data**n, [(self, local_grad)])

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def relu(self):
        return Value(max(0, self.data), [(self, float(self.data > 0))])

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, [(self, 1 - t*t)])

    def backward(self):
        # find all nodes, parents come before their children
        topo = []
        visited = set()

        def visit(v):
            if v not in visited:
                visited.add(v)
                for parent, _ in v.parents:
                    visit(parent)
                topo.append(v)

        visit(self)

        # reset gradients before a new backward pass in this implementation
        # frameworks like PyTorch accumulate leaf gradients unless cleared
        for v in topo:
            v.grad = 0.0

        # derivative of the output with respect to itself is 1
        self.grad = 1.0

        for v in reversed(topo):
            for parent, local_grad in v.parents:
                # += because a node can influence the output through multiple paths
                parent.grad += v.grad * local_grad


if __name__ == "__main__":
    # example 1: simple expression
    a = Value(2)
    b = Value(-3)
    c = a*b + a**2

    c.backward()

    # dc/da = b + 2*a = 1
    # dc/db = a = 2
    print(f"a: {a}")
    print(f"b: {b}")
    print(f"c: {c}")

    # example 2: one neuron
    x1 = Value(2)
    x2 = Value(-1)
    w1 = Value(0.5)
    w2 = Value(0.2)
    b = Value(0.1)

    z = x1*w1 + x2*w2 + b
    a = z.tanh()

    a.backward()

    print(f"neuron output: {a}")
    print(f"dw1: {w1.grad:.4f}")
    print(f"dw2: {w2.grad:.4f}")
    print(f"db: {b.grad:.4f}")

    # example 3: train a linear model using autograd
    # y = 2*x + 1
    X = [0, 1, 2, 3]
    Y = [1, 3, 5, 7]

    w = Value(0)
    b = Value(0)
    learning_rate = 0.1

    for epoch in range(200):
        # build a new graph every iteration
        predictions = [w*x + b for x in X]
        loss = sum((p - y)**2 for p, y in zip(predictions, Y)) / len(X)

        loss.backward()

        # parameter update, not part of the computation graph
        w.data -= learning_rate * w.grad
        b.data -= learning_rate * b.grad

        if epoch % 50 == 0:
            print(f"epoch {epoch}, loss = {loss.data:.6f}")

    print(f"learned w = {w.data:.4f}, b = {b.data:.4f}")
