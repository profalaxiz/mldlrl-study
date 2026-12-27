import numpy as np


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def relu(z):
    return np.maximum(0, z)


def der_relu(z):
    return (z > 0).astype(float)


"""
same network as scratch_forward_backprop.py,
but all samples are processed at once

X: (m, n_features)
W: (n_features, n_units)
b: (n_units,)

Z = X @ W + b -> (m, n_units)
"""


def dense_forward(A_in, W, b, g):
    Z = A_in @ W + b
    A = g(Z)
    return Z, A


def sequential_forward(X, W1, b1, W2, b2, W3, b3):
    Z1, A1 = dense_forward(X, W1, b1, relu)
    Z2, A2 = dense_forward(A1, W2, b2, relu)
    Z3, A3 = dense_forward(A2, W3, b3, sigmoid)
    return Z1, A1, Z2, A2, Z3, A3


"""
backprop using matrix multiplication instead of nested loops

dZ = dA * g'(Z)
dW = A_prev.T @ dZ / m
db = sum(dZ, axis=0) / m
dA_prev = dZ @ W.T

average gradients over the samples only once
"""


def sequential_backprop(X, Y, W1, W2, W3, cache):
    Z1, A1, Z2, A2, Z3, A3 = cache
    m = X.shape[0]

    # output layer (sigmoid + BCE)
    dZ3 = A3 - Y
    dW3 = A2.T @ dZ3 / m
    db3 = dZ3.mean(axis=0)

    # second hidden layer
    dA2 = dZ3 @ W3.T
    dZ2 = dA2 * der_relu(Z2)
    dW2 = A1.T @ dZ2 / m
    db2 = dZ2.mean(axis=0)

    # first hidden layer
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * der_relu(Z1)
    dW1 = X.T @ dZ1 / m
    db1 = dZ1.mean(axis=0)

    return dW1, db1, dW2, db2, dW3, db3


def binary_cross_entropy_from_logits(Y, Z):
    return np.mean(np.logaddexp(0, np.where(Y == 1, -Z, Z)))


def train(X, Y, W1, b1, W2, b2, W3, b3, learning_rate=0.01, epochs=1000):
    Y = np.asarray(Y).reshape(-1, 1)

    # binary classification, one output unit
    if len(X) == 0 or len(X) != len(Y) or W3.shape[1] != 1:
        raise ValueError("expected one binary target per sample")

    W1, b1 = W1.astype(float), b1.astype(float)
    W2, b2 = W2.astype(float), b2.astype(float)
    W3, b3 = W3.astype(float), b3.astype(float)

    for epoch in range(epochs):
        cache = sequential_forward(X, W1, b1, W2, b2, W3, b3)
        loss = binary_cross_entropy_from_logits(Y, cache[-2])

        dW1, db1, dW2, db2, dW3, db3 = sequential_backprop(
            X, Y, W1, W2, W3, cache
        )

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W3 -= learning_rate * dW3
        b3 -= learning_rate * db3

        if epoch % 100 == 0:
            print(f"epoch {epoch}, loss = {loss:.6f}")

    return W1, b1, W2, b2, W3, b3


def predict_proba(X, W1, b1, W2, b2, W3, b3):
    return sequential_forward(X, W1, b1, W2, b2, W3, b3)[-1]


def predict(X, W1, b1, W2, b2, W3, b3):
    p = predict_proba(X, W1, b1, W2, b2, W3, b3)
    return (p >= 0.5).astype(int)


if __name__ == "__main__":
    # same XOR example and initialization as the loop version
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]], dtype=float)
    Y = np.array([[0], [1], [1], [0]])

    rng = np.random.default_rng(2)

    W1 = rng.normal(0, np.sqrt(2 / 2), size=(2, 4))
    b1 = np.zeros(4)

    W2 = rng.normal(0, np.sqrt(2 / 4), size=(4, 4))
    b2 = np.zeros(4)

    W3 = rng.normal(0, np.sqrt(1 / 4), size=(4, 1))
    b3 = np.zeros(1)

    W1, b1, W2, b2, W3, b3 = train(
        X, Y, W1, b1, W2, b2, W3, b3,
        learning_rate=0.1, epochs=1500
    )

    probabilities = predict_proba(X, W1, b1, W2, b2, W3, b3)
    predictions = predict(X, W1, b1, W2, b2, W3, b3)

    print(f"probabilities:\n{probabilities}")
    print(f"predictions: {predictions.ravel()}")
    print(f"targets: {Y.ravel()}")
    print(f"training accuracy: {np.mean(predictions == Y):.2f}")
