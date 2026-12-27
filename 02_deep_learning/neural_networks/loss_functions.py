import numpy as np


# mean squared error (regression)
# average squared difference between prediction and target
def mse(y, y_hat):
    y = np.asarray(y)
    y_hat = np.asarray(y_hat)
    return np.mean((y_hat - y)**2)


def der_mse(y, y_hat):
    # derivative with respect to predictions
    return 2 * (y_hat - y) / y.size


# mean absolute error (regression)
# less sensitive to large errors than MSE
def mae(y, y_hat):
    return np.mean(np.abs(y_hat - y))


def der_mae(y, y_hat):
    # use 0 when y_hat == y
    return np.sign(y_hat - y) / y.size


"""
binary cross entropy (binary classification)

L = -mean(y*log(p) + (1-y)*log(1-p))

p: probability after sigmoid
y: 0 or 1

clip p to avoid log(0)
"""


def binary_cross_entropy(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    return -np.mean(y*np.log(p) + (1-y)*np.log1p(-p))


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


# BCE directly from logits, no need to calculate sigmoid first
def bce_from_logits(y, z):
    # equivalent to log(1 + exp(z)) - y*z, written in a stable way
    return np.mean(np.logaddexp(0, np.where(y == 1, -z, z)))


def der_bce_from_logits(y, z):
    # derivative with respect to logits, not probabilities
    return (sigmoid(z) - y) / y.size


"""
categorical cross entropy (multiclass classification)

Z: (m, K), one row of logits for each sample
y: (m,), integer labels from 0 to K-1

L_i = log(sum(exp(z_j))) - z_target

subtract max(z) before exp for numerical stability
"""


def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(y, Z):
    m = Z.shape[0]
    Z_shifted = Z - Z.max(axis=1, keepdims=True)
    log_sum = np.log(np.exp(Z_shifted).sum(axis=1))
    return np.mean(log_sum - Z_shifted[np.arange(m), y])


def der_cross_entropy(y, Z):
    m = Z.shape[0]
    p = softmax(Z)
    p[np.arange(m), y] -= 1    # p - one-hot targets
    return p / m


if __name__ == "__main__":
    # regression
    y = np.array([2.0, 4.0, 6.0])
    y_hat = np.array([2.5, 3.0, 8.0])

    print(f"MSE: {mse(y, y_hat):.3f}")
    print(f"MAE: {mae(y, y_hat):.3f}")
    print(f"MSE gradient: {der_mse(y, y_hat)}")

    # binary classification
    y = np.array([0, 1, 1, 0])
    z = np.array([-2.0, 2.0, 0.5, 1.0])
    p = sigmoid(z)

    print(f"probabilities: {p}")
    print(f"BCE: {binary_cross_entropy(y, p):.6f}")
    print(f"BCE from logits: {bce_from_logits(y, z):.6f}")
    print(f"BCE gradient: {der_bce_from_logits(y, z)}")

    # multiclass classification
    Z = np.array([[3.0, 1.0, 0.0],
                  [0.5, 2.5, 1.0],
                  [2.0, 1.0, 0.5]])
    y = np.array([0, 1, 2])

    print(f"softmax probabilities:\n{softmax(Z)}")
    print(f"cross entropy: {cross_entropy(y, Z):.6f}")
    print(f"cross entropy gradient:\n{der_cross_entropy(y, Z)}")

    # a confident but wrong prediction gives a much larger loss
    print(f"correct prediction loss: {cross_entropy(np.array([0]), Z[:1]):.3f}")
    print(f"wrong prediction loss: {cross_entropy(np.array([2]), Z[:1]):.3f}")
