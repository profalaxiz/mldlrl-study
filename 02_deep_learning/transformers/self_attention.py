import numpy as np
import matplotlib.pyplot as plt


"""
scaled dot-product attention

Q (queries): what each token is looking for
K (keys): what each token can be matched against
V (values): the information to aggregate

Q = X @ Wq
K = X @ Wk
V = X @ Wv

scores = Q @ K.T / sqrt(d_k)
A = softmax(scores)
output = A @ V

each row of A contains the attention weights for one query
"""


def softmax(Z):
    E = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    d_k = Q.shape[-1]

    # swap last 2 axes so this also works with batched inputs
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)

    A = softmax(scores)
    out = A @ V

    return out, A


def self_attention(X, Wq, Wk, Wv):
    # X: (T, d_model) or (N, T, d_model)
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    return scaled_dot_product_attention(Q, K, V)


if __name__ == "__main__":
    # small example showing how attention mixes value vectors
    Q = np.array([[1., 0.],
                  [0., 1.]])

    K = np.array([[1., 0.],
                  [0., 1.]])

    V = np.array([[10., 20.],
                  [30., 40.]])

    out, A = scaled_dot_product_attention(Q, K, V)

    print(f"attention weights:\n{np.round(A, 3)}")
    print(f"weighted values:\n{np.round(out, 3)}")
    print(f"each row sums to 1: {np.allclose(A.sum(axis=-1), 1)}")


    # self-attention on a sequence of 4 token embeddings
    rng = np.random.default_rng(42)
    words = ["the", "cat", "eats", "food"]

    T = len(words)
    d_model = 8
    d_k = 4
    d_v = 4

    X = rng.normal(size=(T, d_model))

    Wq = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_k))
    Wk = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_k))
    Wv = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_v))

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    out, A = self_attention(X, Wq, Wk, Wv)

    print(f"X: {X.shape}, Q: {Q.shape}, K: {K.shape}, V: {V.shape}")
    print(f"attention matrix: {A.shape}")
    print(f"output: {out.shape}")

    # no mask yet, tokens can attend to earlier and later positions
    print(f"attention weights for cat: {A[1]}")

    plt.figure()
    plt.imshow(A, vmin=0, vmax=1, cmap="Blues")
    plt.xticks(np.arange(T), words)
    plt.yticks(np.arange(T), words)
    plt.xlabel("key token")
    plt.ylabel("query token")
    plt.title("self-attention weights")
    plt.colorbar()


    """
    why divide by sqrt(d_k)?

    if the elements of q and k have mean 0 and variance 1
    and are independent, their dot product has variance d_k

    large dot products can make softmax too sharp
    scaling keeps the typical magnitude more stable
    """

    d_k = 128
    q = rng.normal(size=(2000, d_k))
    k = rng.normal(size=(2000, d_k))

    raw = np.sum(q*k, axis=1)
    scaled = raw / np.sqrt(d_k)

    print(f"std of dot products: {raw.std():.3f}")
    print(f"std after scaling: {scaled.std():.3f}")

    # batch of token embeddings
    X_batch = rng.normal(size=(2, T, d_model))
    out, A = self_attention(X_batch, Wq, Wk, Wv)

    print(f"batched output: {out.shape}")
    print(f"batched attention: {A.shape}")

    plt.show()

    # weights are randomly initialized, attention is not learned yet
    # self-attention = Q, K and V from same sequence
    # cross-attention = Q from one sequence, K and V from another
