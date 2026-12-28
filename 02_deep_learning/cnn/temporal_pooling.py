import numpy as np


"""
temporal pooling for 1D CNNs

X: (batch_size, channels, time_steps)

global average pooling -> one value per channel
global max pooling -> strongest activation per channel

useful when the classifier needs a fixed-size input
but global pooling removes the location of the activations
"""


def global_avg_pool(X):
    return X.mean(axis=2)


def global_max_pool(X):
    return X.max(axis=2)


"""
temporal average pooling with K segments

split the time axis into K non-overlapping segments
take the average within each segment

output shape: (batch_size, channels, K)

preserves some information about when a feature appears
"""


def temporal_avg_pool(X, K=3):
    if not 1 <= K <= X.shape[2]:
        raise ValueError("K must be between 1 and number of time steps")

    segments = np.array_split(X, K, axis=2)
    pooled = [segment.mean(axis=2) for segment in segments]

    return np.stack(pooled, axis=2)


# adaptive average pooling, similar to PyTorch AdaptiveAvgPool1d
# when time_steps is not divisible by K, some windows overlap
def adaptive_avg_pool(X, K=3):
    if K < 1:
        raise ValueError("K must be positive")

    T = X.shape[2]
    pooled = []

    for i in range(K):
        start = i*T // K          # floor
        end = ((i + 1)*T + K - 1) // K    # ceil

        pooled.append(X[:, :, start:end].mean(axis=2))

    return np.stack(pooled, axis=2)


if __name__ == "__main__":
    # same values, but activations appear at different times
    X = np.array([[[6., 6., 0., 0., 0., 0.]],
                  [[0., 0., 0., 0., 6., 6.]]])

    print(f"global average pooling:\n{global_avg_pool(X)}")
    print(f"global max pooling:\n{global_max_pool(X)}")
    print(f"3-segment temporal pooling:\n{temporal_avg_pool(X, K=3)}")

    # global pooling cannot distinguish these two samples
    # temporal pooling keeps the early vs late activation difference

    # if the number of steps is not divisible by K
    X = np.arange(8, dtype=float).reshape(1, 1, 8)
    print(f"non-overlapping segments: {temporal_avg_pool(X, 3)}")
    print(f"adaptive pooling: {adaptive_avg_pool(X, 3)}")

    # example related to TinyML Guitar:
    # 12 channels -> 3 pooled values per channel -> 36 features
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 12, 21))

    pooled = temporal_avg_pool(A, K=3)
    features = pooled.reshape(len(A), -1)

    print(f"feature maps: {A.shape}")
    print(f"pooled shape: {pooled.shape}")
    print(f"flattened shape: {features.shape}")

    # 3 output classes
    W = rng.normal(size=(36, 3))
    b = np.zeros(3)
    logits = features @ W + b

    print(f"logits shape: {logits.shape}")

    # global pooling would need 12*3 + 3 = 39 classifier parameters
    # 3-segment pooling needs 36*3 + 3 = 111 classifier parameters
    print(f"number of classifier parameters: {W.size + b.size}")

