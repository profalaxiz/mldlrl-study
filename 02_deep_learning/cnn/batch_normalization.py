import numpy as np


"""
batch normalization

normalize activations using statistics from a mini batch

x_hat = (x - mean) / sqrt(var + eps)
y = gamma * x_hat + beta

gamma and beta are learned parameters, one of each per channel

for dense layers: X shape (N, C), normalize across N
for conv2d: X shape (N, C, H, W), normalize across N, H, W

do NOT normalize across channels for batch normalization
"""


def get_axes(X):
    if X.ndim == 2:
        return (0,)
    if X.ndim == 4:
        return (0, 2, 3)

    raise ValueError("expected shape (N, C) or (N, C, H, W)")


def broadcast_params(X, p):
    return p.reshape(1, X.shape[1], *([1]*(X.ndim - 2)))


def batch_norm(X, gamma, beta, mean=None, var=None, eps=1e-5):
    axes = get_axes(X)

    # training: calculate mean and variance from this batch
    if mean is None and var is None:
        mean = X.mean(axis=axes)
        var = X.var(axis=axes)
    elif mean is None or var is None:
        raise ValueError("give both mean and var for inference")

    # inference: use previously stored running statistics
    X_hat = (X - broadcast_params(X, mean)) / np.sqrt(broadcast_params(X, var) + eps)
    Y = broadcast_params(X, gamma)*X_hat + broadcast_params(X, beta)

    return Y, X_hat, mean, var


"""
backprop during training (statistics depend on X)

dgamma = sum(dY * X_hat)
dbeta = sum(dY)

dX_hat = dY * gamma

use the chain rule through mean and variance
"""


def batch_norm_backward(dY, X_hat, gamma, var, eps=1e-5):
    axes = get_axes(X_hat)

    dgamma = (dY*X_hat).sum(axis=axes)
    dbeta = dY.sum(axis=axes)
    dX_hat = dY*broadcast_params(X_hat, gamma)

    dX = (
        dX_hat
        - dX_hat.mean(axis=axes, keepdims=True)
        - X_hat*(dX_hat*X_hat).mean(axis=axes, keepdims=True)
    ) / np.sqrt(broadcast_params(X_hat, var) + eps)

    return dX, dgamma, dbeta


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # 4 samples, 3 features
    X = rng.normal(10, 3, size=(4, 3))
    gamma = np.ones(3)
    beta = np.zeros(3)

    Y, X_hat, mean, var = batch_norm(X, gamma, beta)

    print(f"original mean: {mean}")
    print(f"original variance: {var}")
    print(f"normalized mean: {Y.mean(axis=0)}")
    print(f"normalized variance: {Y.var(axis=0)}")

    # convolutional feature maps
    X = rng.normal(10, 3, size=(8, 4, 6, 6))
    gamma = np.ones(4)
    beta = np.zeros(4)

    Y, X_hat, mean, var = batch_norm(X, gamma, beta)

    print(f"input shape: {X.shape}")
    print(f"output shape: {Y.shape}")
    print(f"mean per channel: {Y.mean(axis=(0, 2, 3))}")

    # example upstream gradient
    dY = rng.normal(size=Y.shape)
    dX, dgamma, dbeta = batch_norm_backward(dY, X_hat, gamma, var)
    print(f"gradient shapes: {dX.shape}, {dgamma.shape}, {dbeta.shape}")


    """
    running statistics for inference

    running = (1 - momentum)*running + momentum*batch_stat

    here use batch population variance for simplicity
    PyTorch BatchNorm uses a corrected variance for its running estimate
    """

    running_mean = np.zeros(4)
    running_var = np.ones(4)
    momentum = 0.1

    for i in range(50):
        X_batch = rng.normal(10, 3, size=(8, 4, 6, 6))

        _, _, mean, var = batch_norm(X_batch, gamma, beta)

        running_mean = (1 - momentum)*running_mean + momentum*mean
        running_var = (1 - momentum)*running_var + momentum*var

    X_test = rng.normal(10, 3, size=(2, 4, 6, 6))

    Y_test, _, _, _ = batch_norm(X_test, gamma, beta, running_mean, running_var)
    Y_single, _, _, _ = batch_norm(X_test[:1], gamma, beta, running_mean, running_var)

    # inference should not depend on the other samples in a test batch
    print(f"same single prediction: {np.allclose(Y_test[:1], Y_single)}")

    # in PyTorch -> nn.BatchNorm2d(C)
    # model.train(): update running stats and normalize using batch stats
    # model.eval(): normalize using running stats (default configuration)
    # batch norm behaves differently from layer norm used in transformers
