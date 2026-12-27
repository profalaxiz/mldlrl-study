import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    z = np.exp(-np.abs(x))    # avoid overflow for large negative values
    return np.where(x >= 0, 1 / (1 + z), z / (1 + z))


"""
dense layer:

a_in: (n_features,)
W: (n_features, n_units)
b: (n_units,)

each column in W contains the weights of one neuron
"""


def dense(a_in, W, b, g):
    units = W.shape[1]
    a_out = np.zeros(units)

    for j in range(units):
        w = W[:, j]
        z = np.dot(a_in, w) + b[j]
        a_out[j] = g(z)

    return a_out


# vectorized implementation, works for both one sample and a batch
def dense_v(A_in, W, B, g):
    return g(A_in @ W + B)


def sequential(x, W1, b1, W2, b2):
    a1 = dense(x, W1, b1, sigmoid)
    a2 = dense(a1, W2, b2, sigmoid)
    return a2


def predict(X, W1, b1, W2, b2):
    m = X.shape[0]
    p = np.zeros((m, W2.shape[1]))

    for i in range(m):
        p[i] = sequential(X[i], W1, b1, W2, b2)

    return p


# dot product
a = np.array([1, 2])
w = np.array([3, 4])

print(f"a   .  w  = {np.dot(a, w)}")
print(f"a.T .  w  = {np.dot(a.T, w)}")

# transpose has no effect on a 1D array
print(a.shape, a.T.shape)
print(a.reshape(-1, 1).shape)    # column vector


# example: 2 input features -> 3 hidden units -> 1 output unit
X = np.array([[1, 2],
              [2, 1],
              [0, 1]])

W1 = np.array([[0.2, -0.4, 0.5],
               [0.1, 0.3, -0.2]])
b1 = np.array([0.1, 0.0, -0.1])

W2 = np.array([[0.4],
               [-0.3],
               [0.2]])
b2 = np.array([0.1])

# forward prop, one sample
a1 = dense(X[0], W1, b1, sigmoid)
a2 = dense(a1, W2, b2, sigmoid)

print(f"hidden layer output: {a1}")
print(f"final output: {a2}")

# predictions for all samples using loops
p = predict(X, W1, b1, W2, b2)
print(f"predictions:\n{p}")

# same forward prop using matrix multiplication
A1 = dense_v(X, W1, b1, sigmoid)    # (3, 2) @ (2, 3) -> (3, 3)
A2 = dense_v(A1, W2, b2, sigmoid)   # (3, 3) @ (3, 1) -> (3, 1)

print(f"vectorized predictions:\n{A2}")
print(f"same results: {np.allclose(p, A2)}")

# sigmoid outputs probabilities, threshold to get binary predictions
print(f"predicted classes:\n{(p >= 0.5).astype(int)}")

