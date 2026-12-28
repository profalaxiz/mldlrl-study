import numpy as np


"""
residual connection (skip connection)

instead of learning H(x) directly, learn F(x) = H(x) - x

H(x) = x + F(x)

gives the gradient a direct path through the identity connection
helps train deeper networks, but does not guarantee stable gradients

x and F(x) must have the same shape before adding
"""


def residual_forward(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = np.maximum(0, Z1)

    F = A1 @ W2 + b2
    Y = X + F

    return Z1, A1, F, Y


def residual_backward(X, W1, W2, dY, cache):
    Z1, A1, F, Y = cache

    # Y = X + F -> dF = dY, direct gradient to X is also dY
    dF = dY

    dW2 = A1.T @ dF
    db2 = dF.sum(axis=0)

    dA1 = dF @ W2.T
    dZ1 = dA1*(Z1 > 0)
    dW1 = X.T @ dZ1
    db1 = dZ1.sum(axis=0)

    dX_branch = dZ1 @ W1.T
    dX = dY + dX_branch

    return dX, dW1, db1, dW2, db2


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # simple residual block using dense layers to understand the math
    X = rng.normal(size=(3, 4))
    W1 = rng.normal(0, 0.1, size=(4, 6))
    b1 = np.zeros(6)
    W2 = rng.normal(0, 0.1, size=(6, 4))
    b2 = np.zeros(4)

    cache = residual_forward(X, W1, b1, W2, b2)
    Y = cache[-1]

    print(f"input shape: {X.shape}")
    print(f"output shape: {Y.shape}")

    # if F(x) = 0, the identity connection keeps the original input
    Y_identity = residual_forward(X, W1, b1, np.zeros_like(W2), b2)[-1]
    print(f"identity mapping: {np.allclose(X, Y_identity)}")

    dY = np.ones_like(Y)
    dX, dW1, db1, dW2, db2 = residual_backward(X, W1, W2, dY, cache)

    print(f"input gradient:\n{dX}")

    # with zero residual weights, direct gradient is still preserved
    cache = residual_forward(X, W1, b1, np.zeros_like(W2), b2)
    dX, _, _, _, _ = residual_backward(X, W1, np.zeros_like(W2), dY, cache)
    print(f"identity gradient: {np.allclose(dX, dY)}")

    # if the number of features changes, use a learned projection
    W_skip = rng.normal(size=(4, 8))
    W2 = rng.normal(size=(6, 8))

    F = np.maximum(0, X @ W1 + b1) @ W2
    Y = X @ W_skip + F

    print(f"projected output shape: {Y.shape}")

    """
    residual block in a CNN (same spatial dimensions)

    x -> conv -> batch norm -> relu -> conv -> batch norm -> F(x)
    y = relu(x + F(x))

    if channel count or spatial size changes:
        use a 1x1 convolution on the skip path, with matching stride

    in transformers, residual addition also connects attention and FFN
    """


    try:
        import torch
        from torch import nn
    except ImportError:
        print("install pytorch to run the CNN residual block example")
    else:
        class ResidualBlock(nn.Module):
            def __init__(self, in_channels, out_channels, stride=1):
                super().__init__()

                self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                                       stride=stride, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(out_channels)
                self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                                       padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(out_channels)
                self.relu = nn.ReLU()

                if in_channels == out_channels and stride == 1:
                    self.skip = nn.Identity()
                else:
                    self.skip = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                        nn.BatchNorm2d(out_channels)
                    )

            def forward(self, X):
                F = self.relu(self.bn1(self.conv1(X)))
                F = self.bn2(self.conv2(F))

                return self.relu(self.skip(X) + F)


        torch.manual_seed(42)
        X = torch.randn(2, 8, 16, 16)

        block = ResidualBlock(8, 8)
        print(f"same-size residual block: {block(X).shape}")

        block = ResidualBlock(8, 16, stride=2)
        print(f"downsampling residual block: {block(X).shape}")
