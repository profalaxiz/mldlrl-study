import numpy as np


"""
small CNN from scratch (numpy only)

8x8 input -> convolution (4 filters, 3x3) -> 4x6x6
           -> relu
           -> 2x2 average pooling -> 4x3x3
           -> flatten -> 36 features
           -> dense layer -> 2 logits

all weights, including the convolution kernels, are trained
"""


def conv_forward(X, W, b):
    N, C, H, width = X.shape
    F, _, kh, kw = W.shape
    out_h = H - kh + 1
    out_w = width - kw + 1

    Z = np.zeros((N, F, out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            window = X[:, :, i:i + kh, j:j + kw]

            # sum over input channels, kernel rows and cols
            Z[:, :, i, j] = np.einsum("nchw,fchw->nf", window, W) + b

    return Z


def conv_backward(X, W, dZ):
    _, _, kh, kw = W.shape
    dW = np.zeros_like(W)
    db = dZ.sum(axis=(0, 2, 3))
    dX = np.zeros_like(X, dtype=float)

    for i in range(dZ.shape[2]):
        for j in range(dZ.shape[3]):
            window = X[:, :, i:i + kh, j:j + kw]
            dz = dZ[:, :, i, j]

            # accumulate kernel gradients across all windows and samples
            dW += np.einsum("nchw,nf->fchw", window, dz)

            # windows overlap, so gradients to X must be added
            dX[:, :, i:i + kh, j:j + kw] += np.einsum("nf,fchw->nchw", dz, W)

    return dX, dW, db


def avg_pool(A):
    N, C, H, W = A.shape
    # 2x2 windows, stride 2, even H and W only
    return A.reshape(N, C, H//2, 2, W//2, 2).mean(axis=(3, 5))


def avg_pool_backward(dP):
    # distribute each gradient equally to its four inputs
    return np.repeat(np.repeat(dP, 2, axis=2), 2, axis=3) / 4


def forward(X, W1, b1, W2, b2):
    Z1 = conv_forward(X, W1, b1)
    A1 = np.maximum(0, Z1)
    P = avg_pool(A1)
    F = P.reshape(len(X), -1)

    Z2 = F @ W2 + b2

    # softmax, subtract max logits for stability
    E = np.exp(Z2 - Z2.max(axis=1, keepdims=True))
    A2 = E / E.sum(axis=1, keepdims=True)

    return Z1, A1, P, F, Z2, A2


def cross_entropy(Z, y):
    Z = Z - Z.max(axis=1, keepdims=True)
    return np.mean(np.log(np.exp(Z).sum(axis=1)) - Z[np.arange(len(y)), y])


def backprop(X, y, W1, W2, cache):
    Z1, A1, P, F, Z2, A2 = cache
    m = len(X)

    # softmax + cross entropy: dZ2 = (p - one-hot target) / m
    dZ2 = A2.copy()
    dZ2[np.arange(m), y] -= 1
    dZ2 /= m

    dW2 = F.T @ dZ2
    db2 = dZ2.sum(axis=0)

    dF = dZ2 @ W2.T
    dP = dF.reshape(P.shape)
    dA1 = avg_pool_backward(dP)
    dZ1 = dA1 * (Z1 > 0)    # relu derivative

    _, dW1, db1 = conv_backward(X, W1, dZ1)

    # dZ2 was already divided by m, do not average again
    return dW1, db1, dW2, db2


def train(X, y, W1, b1, W2, b2, learning_rate=0.1, epochs=100):
    for epoch in range(epochs):
        cache = forward(X, W1, b1, W2, b2)
        loss = cross_entropy(cache[-2], y)

        dW1, db1, dW2, db2 = backprop(X, y, W1, W2, cache)

        W1 -= learning_rate*dW1
        b1 -= learning_rate*db1
        W2 -= learning_rate*dW2
        b2 -= learning_rate*db2

        if epoch % 20 == 0:
            print(f"epoch {epoch}, loss = {loss:.4f}")

    return W1, b1, W2, b2


def predict(X, W1, b1, W2, b2):
    p = forward(X, W1, b1, W2, b2)[-1]
    return np.argmax(p, axis=1)


# small synthetic images: horizontal vs vertical lines
def make_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.08, size=(n, 1, 8, 8))
    y = np.arange(n) % 2
    rng.shuffle(y)

    for i in range(n):
        pos = rng.integers(1, 7)
        start = rng.integers(0, 4)

        if y[i] == 0:
            X[i, 0, pos, start:start + 5] += 1
        else:
            X[i, 0, start:start + 5, pos] += 1

    return X, y


if __name__ == "__main__":
    X_train, y_train = make_data(160, seed=42)
    X_test, y_test = make_data(80, seed=43)

    rng = np.random.default_rng(42)

    # He initialization for convolution + relu
    W1 = rng.normal(0, np.sqrt(2 / 9), size=(4, 1, 3, 3))
    b1 = np.zeros(4)

    W2 = rng.normal(0, np.sqrt(1 / 36), size=(36, 2))
    b2 = np.zeros(2)

    print(f"number of parameters: {W1.size + b1.size + W2.size + b2.size}")

    W1, b1, W2, b2 = train(
        X_train, y_train, W1, b1, W2, b2,
        learning_rate=0.3, epochs=200
    )

    print(f"training accuracy: {np.mean(predict(X_train, W1, b1, W2, b2) == y_train):.3f}")
    print(f"test accuracy: {np.mean(predict(X_test, W1, b1, W2, b2) == y_test):.3f}")

