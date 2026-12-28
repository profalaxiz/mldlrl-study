import numpy as np


"""
pooling -> reduce spatial or temporal dimensions

max pooling: keep the largest activation in each window
average pooling: take the mean of the activations in each window

no learnable weights or biases
usually used after convolution and an activation function

output size = floor((input_size - pool_size) / stride) + 1
no padding in these examples
"""


def pool1d(x, pool_size=2, stride=2, mode="max"):
    out_size = (len(x) - pool_size) // stride + 1
    out = np.zeros(out_size)

    for i in range(out_size):
        window = x[i*stride:i*stride + pool_size]

        if mode == "max":
            out[i] = np.max(window)
        elif mode == "avg":
            out[i] = np.mean(window)
        else:
            raise ValueError("mode must be max or avg")

    return out


def pool2d(X, pool_size=2, stride=2, mode="max"):
    H, W = X.shape
    out_h = (H - pool_size) // stride + 1
    out_w = (W - pool_size) // stride + 1
    out = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            row = i*stride
            col = j*stride
            window = X[row:row + pool_size, col:col + pool_size]

            if mode == "max":
                out[i, j] = np.max(window)
            elif mode == "avg":
                out[i, j] = np.mean(window)
            else:
                raise ValueError("mode must be max or avg")

    return out


"""
backprop through pooling

max pooling: gradient goes to the position of the max value
average pooling: divide the gradient equally among all positions

if windows overlap, gradients must be added, not overwritten
for ties in max pooling, use the first maximum
"""


def pool2d_backward(X, d_out, pool_size=2, stride=2, mode="max"):
    dX = np.zeros_like(X, dtype=float)

    for i in range(d_out.shape[0]):
        for j in range(d_out.shape[1]):
            row = i*stride
            col = j*stride
            window = X[row:row + pool_size, col:col + pool_size]

            if mode == "max":
                r, c = np.unravel_index(np.argmax(window), window.shape)
                dX[row + r, col + c] += d_out[i, j]

            elif mode == "avg":
                dX[row:row + pool_size, col:col + pool_size] += d_out[i, j] / (pool_size**2)

            else:
                raise ValueError("mode must be max or avg")

    return dX


if __name__ == "__main__":
    x = np.array([1, 3, 2, 4, 5, 1])
    print(f"1D max pooling: {pool1d(x)}")
    print(f"1D avg pooling: {pool1d(x, mode='avg')}")

    X = np.array([[1, 3, 2, 0],
                  [4, 2, 1, 5],
                  [0, 1, 6, 2],
                  [2, 3, 4, 1]])

    Z_max = pool2d(X)
    Z_avg = pool2d(X, mode="avg")

    print(f"max pooling:\n{Z_max}")
    print(f"avg pooling:\n{Z_avg}")

    dZ = np.ones_like(Z_max)
    print(f"max pool gradient:\n{pool2d_backward(X, dZ)}")
    print(f"avg pool gradient:\n{pool2d_backward(X, dZ, mode='avg')}")

    # pooling is applied independently to each channel
    A = np.stack((X, X + 10))
    pooled = np.array([pool2d(channel) for channel in A])

    print(f"input shape: {A.shape}")
    print(f"pooled shape: {pooled.shape}")

# pooling can make a feature less sensitive to small shifts
# it also loses spatial detail, especially when used repeatedly
