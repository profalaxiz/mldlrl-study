import numpy as np


"""
multi-head attention

instead of one large attention operation,
split projected Q, K and V into H heads

d_head = d_model / n_heads
each head computes its own attention weights

concatenate the head outputs, then apply output projection Wo

X: (N, T, d_model)
Q/K/V after splitting: (N, H, T, d_head)
attention weights: (N, H, T, T)
"""


def softmax(Z):
    E = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)


def split_heads(X, n_heads):
    N, T, D = X.shape

    if D % n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")

    d_head = D // n_heads

    # (N, T, D) -> (N, T, H, d_head) -> (N, H, T, d_head)
    return X.reshape(N, T, n_heads, d_head).transpose(0, 2, 1, 3)


def combine_heads(X):
    N, H, T, d_head = X.shape

    # move heads next to the last dimension, then concatenate
    return X.transpose(0, 2, 1, 3).reshape(N, T, H*d_head)


def multihead_attention(X, Wq, Wk, Wv, Wo, n_heads):
    Q = split_heads(X @ Wq, n_heads)
    K = split_heads(X @ Wk, n_heads)
    V = split_heads(X @ Wv, n_heads)

    d_head = Q.shape[-1]

    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_head)
    A = softmax(scores)

    heads = A @ V

    out = combine_heads(heads) @ Wo

    return out, A


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    N = 2
    T = 5
    d_model = 12
    n_heads = 3
    d_head = d_model // n_heads

    X = rng.normal(size=(N, T, d_model))

    # each projection contains the weights for all heads
    Wq = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model))
    Wk = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model))
    Wv = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model))
    Wo = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model))

    Q = split_heads(X @ Wq, n_heads)

    print(f"input shape: {X.shape}")
    print(f"query shape after splitting: {Q.shape}")
    print(f"head dimension: {d_head}")

    out, A = multihead_attention(X, Wq, Wk, Wv, Wo, n_heads)

    print(f"attention shape: {A.shape}")
    print(f"output shape: {out.shape}")
    print(f"first token head 0: {A[0, 0, 0]}")
    print(f"first token head 1: {A[0, 1, 0]}")
    print(f"every attention row sums to 1: {np.allclose(A.sum(axis=-1), 1)}")


    # compare to calculating each head separately
    heads = []

    for i in range(n_heads):
        start = i*d_head
        end = start + d_head

        q = X @ Wq[:, start:end]
        k = X @ Wk[:, start:end]
        v = X @ Wv[:, start:end]

        scores = q @ k.swapaxes(-1, -2) / np.sqrt(d_head)
        a = softmax(scores)
        heads.append(a @ v)

    out_separate = np.concatenate(heads, axis=-1) @ Wo

    print(f"same as separate heads: {np.allclose(out, out_separate)}")

    # standard MHA, without biases: 4*d_model*d_model parameters
    print(f"number of parameters: {Wq.size + Wk.size + Wv.size + Wo.size}")

    # increasing n_heads while keeping d_model fixed does not
    # increase the number of projection parameters
    # different heads may learn different patterns during training
    # these are random weights, not trained attention heads
