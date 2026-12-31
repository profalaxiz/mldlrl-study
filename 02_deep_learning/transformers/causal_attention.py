import numpy as np
import matplotlib.pyplot as plt


"""
causal self-attention (masked attention)

for next-token prediction, token i must not be able to see tokens j > i

the attention mask is lower triangular, including the diagonal
True: allowed attention
False: blocked attention

set blocked logits to -inf BEFORE softmax
exp(-inf) = 0, so future tokens get zero attention
"""


def softmax(Z):
    E = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)


def causal_mask(T):
    return np.tril(np.ones((T, T), dtype=bool))


def attention(Q, K, V, causal=False):
    d_k = Q.shape[-1]

    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)

    if causal:
        # square self-attention, same query and key sequence length
        mask = causal_mask(Q.shape[-2])
        scores = np.where(mask, scores, -np.inf)

    A = softmax(scores)

    return A @ V, A


def causal_self_attention(X, Wq, Wk, Wv):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    return attention(Q, K, V, causal=True)


if __name__ == "__main__":
    words = ["the", "cat", "eats", "food"]
    T = len(words)

    print(f"causal mask:\n{causal_mask(T).astype(int)}")

    # if every score is the same, attention is uniform over allowed positions
    scores = np.zeros((T, T))
    masked_scores = np.where(causal_mask(T), scores, -np.inf)

    print(f"masked scores:\n{masked_scores}")
    print(f"uniform causal attention:\n{np.round(softmax(masked_scores), 3)}")


    rng = np.random.default_rng(42)
    d_model = 8

    X = rng.normal(size=(T, d_model))

    Wq = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model))
    Wk = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model))
    Wv = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model))

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    out_full, A_full = attention(Q, K, V)
    out_causal, A_causal = attention(Q, K, V, causal=True)

    print(f"causal attention:\n{np.round(A_causal, 3)}")

    print(f"future weights are zero: {np.allclose(A_causal[np.triu_indices(T, k=1)], 0)}")
    print(f"each row sums to 1: {np.allclose(A_causal.sum(axis=-1), 1)}")


    # verify that changing future inputs cannot affect earlier outputs
    X_changed = X.copy()
    X_changed[2:] = rng.normal(size=X_changed[2:].shape)

    changed_causal, _ = causal_self_attention(X_changed, Wq, Wk, Wv)
    changed_full, _ = attention(X_changed @ Wq, X_changed @ Wk, X_changed @ Wv)

    print(f"first 2 causal outputs unchanged: {np.allclose(out_causal[:2], changed_causal[:2])}")
    print(f"first 2 unmasked outputs unchanged: {np.allclose(out_full[:2], changed_full[:2])}")

    # processing only the prefix must give the same prefix outputs
    prefix_out, _ = causal_self_attention(X[:2], Wq, Wk, Wv)
    print(f"prefix invariance: {np.allclose(prefix_out, out_causal[:2])}")


    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    for ax, A, name in zip(axes, [A_full, A_causal], ["unmasked", "causal"]):
        plot = ax.imshow(A, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(np.arange(T), words)
        ax.set_yticks(np.arange(T), words)
        ax.set_xlabel("key token")
        ax.set_ylabel("query token")
        ax.set_title(name)

    fig.colorbar(plot, ax=axes, shrink=0.8)
    plt.show()

    """
    during training:
        input:  the cat eats
        target: cat eats food

    all positions can be processed in parallel,
    but each position can only use its own token and earlier tokens

    during generation, append one predicted token at a time

    causal mask is different from a padding mask
    this example has no padding or fully masked rows
    """
