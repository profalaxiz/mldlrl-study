import numpy as np
import matplotlib.pyplot as plt


# sigmoid
# maps values to (0, 1), commonly used for binary classification
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))    # avoid overflow for large negative values
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def der_sigmoid(z):
    a = sigmoid(z)
    return a * (1 - a)


# tanh
# maps values to (-1, 1), centered around 0
def tanh(z):
    return np.tanh(z)


def der_tanh(z):
    return 1 - tanh(z)**2


# relu
# at z = 0, use 0 as the derivative
def relu(z):
    return np.maximum(0, z)


def der_relu(z):
    return (np.asarray(z) > 0).astype(float)


# leaky relu
# keep a small gradient for negative inputs
def leaky_relu(z, alpha=0.01):
    z = np.asarray(z)
    return np.where(z > 0, z, alpha*z)


def der_leaky_relu(z, alpha=0.01):
    return np.where(np.asarray(z) > 0, 1.0, alpha)


# gelu (tanh approximation)
# unlike relu, gelu smoothly weights the input instead of using a hard cutoff
def gelu(z):
    z = np.asarray(z, dtype=float)
    u = np.sqrt(2 / np.pi) * (z + 0.044715*z**3)
    return 0.5 * z * (1 + np.tanh(u))


def der_gelu(z):
    z = np.asarray(z, dtype=float)
    u = np.sqrt(2 / np.pi) * (z + 0.044715*z**3)
    t = np.tanh(u)
    du = np.sqrt(2 / np.pi) * (1 + 3*0.044715*z**2)
    return 0.5 * (1 + t) + 0.5 * z * (1 - t**2) * du


"""
softmax -> converts logits into class probabilities

P(y = k | x) = exp(z_k) / sum(exp(z_j))

subtract the largest logit before exp to avoid overflow
axis=-1 means calculate probabilities across classes
"""


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def der_softmax(z):
    # Jacobian for one sample only, shape (n_classes, n_classes)
    p = softmax(z)
    return np.diag(p) - np.outer(p, p)


if __name__ == "__main__":
    x = np.linspace(-5, 5, 200)

    functions = [
        ("sigmoid", sigmoid, der_sigmoid),
        ("tanh", tanh, der_tanh),
        ("relu", relu, der_relu),
        ("leaky relu", leaky_relu, der_leaky_relu),
        ("gelu", gelu, der_gelu)
    ]

    plt.figure()
    for name, g, dg in functions:
        plt.plot(x, g(x), label=name)

    plt.xlabel("z")
    plt.ylabel("g(z)")
    plt.legend()

    plt.figure()
    for name, g, dg in functions:
        plt.plot(x, dg(x), label=name)

    plt.xlabel("z")
    plt.ylabel("g'(z)")
    plt.legend()

    # sigmoid and tanh can saturate -> very small gradients
    print(f"sigmoid derivative at 10: {der_sigmoid(10):.6f}")

    # one sample with 3 classes
    z = np.array([2.0, 1.0, 0.1])
    p = softmax(z)

    print(f"probabilities: {p}")
    print(f"sum of probabilities: {p.sum()}")
    print(f"softmax Jacobian:\n{der_softmax(z)}")

    # unlike sigmoid, softmax outputs depend on each other
    # with categorical cross entropy, dL/dz simplifies to p - y
    plt.show()
