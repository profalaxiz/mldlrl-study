import numpy as np
import matplotlib.pyplot as plt


"""
convolution in CNNs

slide a small kernel over the input and calculate a weighted sum
technically CNN layers perform cross-correlation, the kernel is not flipped

stride: how many positions the kernel moves at each step
padding: add values (usually zeros) around the input
dilation: spacing between kernel elements

output size = floor((input_size + 2*padding - kernel_size) / stride) + 1
this formula assumes dilation = 1
"""


def conv1d(x, kernel, b=0, stride=1, padding=0):
    x = np.pad(x, (padding, padding))
    k = len(kernel)
    out_size = (len(x) - k) // stride + 1
    z = np.zeros(out_size)

    for i in range(out_size):
        start = i*stride
        window = x[start:start + k]
        z[i] = np.sum(window*kernel) + b

    return z


def conv2d(x, kernel, b=0, stride=1, padding=0):
    x = np.pad(x, ((padding, padding), (padding, padding)))
    H, W = x.shape
    kh, kw = kernel.shape

    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    z = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            row = i*stride
            col = j*stride
            window = x[row:row + kh, col:col + kw]
            z[i, j] = np.sum(window*kernel) + b

    return z


"""
multiple input channels and filters

X: (C_in, H, W)
W: (C_out, C_in, kh, kw)
b: (C_out,)

each filter contains one kernel for every input channel
sum across all input channels, then add one bias per filter
"""


def conv2d_multi(X, W, b, stride=1, padding=0):
    outputs = []

    for i in range(W.shape[0]):
        z = conv2d(X[0], W[i, 0], stride=stride, padding=padding)

        for c in range(1, X.shape[0]):
            z += conv2d(X[c], W[i, c], stride=stride, padding=padding)

        outputs.append(z + b[i])

    return np.array(outputs)


if __name__ == "__main__":
    # 1D convolution, signal or time series
    x = np.array([1., 2., 3., 4., 5.])
    kernel = np.array([-1., 0., 1.])

    print(f"1D convolution: {conv1d(x, kernel)}")
    print(f"with padding: {conv1d(x, kernel, padding=1)}")
    print(f"with stride 2: {conv1d(x, kernel, stride=2, padding=1)}")


    # 2D convolution, simple edge detection
    X = np.array([[0, 0, 0, 5, 5, 5],
                  [0, 0, 0, 5, 5, 5],
                  [0, 0, 0, 5, 5, 5],
                  [0, 0, 0, 5, 5, 5],
                  [0, 0, 0, 5, 5, 5]], dtype=float)

    kernel = np.array([[-1, 0, 1],
                       [-1, 0, 1],
                       [-1, 0, 1]])

    Z = conv2d(X, kernel)
    print(f"2D output:\n{Z}")
    print(f"input shape: {X.shape}, output shape: {Z.shape}")
    print(f"shape with padding: {conv2d(X, kernel, padding=1).shape}")

    plt.figure()
    plt.subplot(1, 2, 1)
    plt.imshow(X, cmap="gray")
    plt.title("input")

    plt.subplot(1, 2, 2)
    plt.imshow(Z, cmap="gray")
    plt.title("feature map")
    plt.tight_layout()


    # 3 input channels, 4 filters
    rng = np.random.default_rng(42)
    X = rng.normal(size=(3, 8, 8))
    W = rng.normal(size=(4, 3, 3, 3))
    b = np.zeros(4)

    Z = conv2d_multi(X, W, b, padding=1)

    print(f"multi-channel output shape: {Z.shape}")
    print(f"number of parameters: {W.size + b.size}")

    # parameters = C_out * (C_in * kh * kw + 1)
    # weight sharing -> the same filter is used at every spatial position

    plt.show()


"""
receptive field -> the region of the original input that affects one output

two 3x3 conv layers with stride 1 have a 5x5 receptive field
with stride > 1, later layers cover the input more quickly

r_new = r_old + (kernel_size - 1) * jump_old
jump_new = jump_old * stride

start with r = 1 and jump = 1
"""
