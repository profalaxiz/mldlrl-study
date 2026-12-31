import numpy as np


"""
decoder-only transformer block (pre-norm)

1. layer normalization
2. causal multi-head self-attention
3. residual connection
4. layer normalization
5. feed-forward network (FFN)
6. residual connection

X = X + attention(layer_norm(X))
X = X + ffn(layer_norm(X))

input / output shape: (N, T, d_model)
"""


def softmax(Z):
    E = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)


def layer_norm(X, gamma, beta, eps=1e-5):
    # normalize across the feature dimensions of each token
    # not across the batch or sequence (unlike batch norm)
    mean = X.mean(axis=-1, keepdims=True)
    var = X.var(axis=-1, keepdims=True)

    X_hat = (X - mean) / np.sqrt(var + eps)

    return gamma*X_hat + beta


def gelu(X):
    # tanh approximation of GELU
    return 0.5*X*(1 + np.tanh(np.sqrt(2/np.pi)*(X + 0.044715*X**3)))


def split_heads(X, n_heads):
    N, T, D = X.shape

    if D % n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")

    return X.reshape(N, T, n_heads, D//n_heads).transpose(0, 2, 1, 3)


def combine_heads(X):
    N, H, T, d_head = X.shape
    return X.transpose(0, 2, 1, 3).reshape(N, T, H*d_head)


def causal_multihead_attention(X, Wq, Wk, Wv, Wo, n_heads):
    Q = split_heads(X @ Wq, n_heads)
    K = split_heads(X @ Wk, n_heads)
    V = split_heads(X @ Wv, n_heads)

    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(Q.shape[-1])

    T = X.shape[1]
    mask = np.tril(np.ones((T, T), dtype=bool))

    scores = np.where(mask, scores, -np.inf)
    A = softmax(scores)

    out = combine_heads(A @ V) @ Wo

    return out, A


def feed_forward(X, W1, b1, W2, b2):
    # applied separately to every token, same weights for each token
    # (N, T, d_model) -> (N, T, d_ff) -> (N, T, d_model)
    Z = gelu(X @ W1 + b1)
    return Z @ W2 + b2


def init_block(d_model, d_ff, rng):
    # small weights for a demonstration, no training yet
    params = {
        "Wq": rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model)),
        "Wk": rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model)),
        "Wv": rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model)),
        "Wo": rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_model)),
        "W1": rng.normal(0, 1/np.sqrt(d_model), size=(d_model, d_ff)),
        "b1": np.zeros(d_ff),
        "W2": rng.normal(0, 1/np.sqrt(d_ff), size=(d_ff, d_model)),
        "b2": np.zeros(d_model),
        "gamma1": np.ones(d_model),
        "beta1": np.zeros(d_model),
        "gamma2": np.ones(d_model),
        "beta2": np.zeros(d_model)
    }

    return params


def transformer_block(X, params, n_heads):
    # attention mixes information between token positions
    X_norm = layer_norm(X, params["gamma1"], params["beta1"])

    attn_out, A = causal_multihead_attention(
        X_norm, params["Wq"], params["Wk"],
        params["Wv"], params["Wo"], n_heads
    )

    X = X + attn_out

    # FFN transforms the representation of each token independently
    X_norm = layer_norm(X, params["gamma2"], params["beta2"])
    ffn_out = feed_forward(
        X_norm, params["W1"], params["b1"], params["W2"], params["b2"]
    )

    X = X + ffn_out

    return X, A


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    N = 2
    T = 4
    V = 16       # vocabulary size
    d_model = 8
    n_heads = 2
    d_ff = 32    # hidden dimension in the FFN

    ids = np.array([[1, 5, 2, 7],
                    [1, 4, 3, 6]])

    E = rng.normal(0, 0.2, size=(V, d_model))

    # learned absolute positional embeddings (random for this example)
    P = rng.normal(0, 0.02, size=(T, d_model))
    X = E[ids] + P

    params = init_block(d_model, d_ff, rng)
    out, A = transformer_block(X, params, n_heads)

    print(f"input ids: {ids.shape}")
    print(f"token representations: {X.shape}")
    print(f"attention weights: {A.shape}")
    print(f"block output shape: {out.shape}")
    print(f"block parameters: {sum(p.size for p in params.values())}")


    # verify that the full block cannot access future tokens
    X_changed = X.copy()
    X_changed[:, 2:] = rng.normal(size=X_changed[:, 2:].shape)

    changed_out, _ = transformer_block(X_changed, params, n_heads)

    print(f"first 2 outputs unchanged: {np.allclose(out[:, :2], changed_out[:, :2])}")


    """
    stack multiple transformer blocks

    each block has its own weights, but keeps the same shape
    then apply final normalization and a language modeling head
    """

    params2 = init_block(d_model, d_ff, rng)
    out, _ = transformer_block(out, params2, n_heads)

    out = layer_norm(out, np.ones(d_model), np.zeros(d_model))

    W_lm = rng.normal(0, 1/np.sqrt(d_model), size=(d_model, V))
    logits = out @ W_lm

    print(f"LM logits shape: {logits.shape}")    # (N, T, vocab_size)

    # use the last position to predict the next token at inference time
    probabilities = softmax(logits[:, -1])
    next_ids = np.argmax(probabilities, axis=-1)

    print(f"next token ids: {next_ids}")
    print(f"probability shape: {probabilities.shape}")

    # during training use next-token cross entropy at every valid position
    # random weights here -> predictions are meaningless
    # this is a simplified pre-norm decoder block, not an exact Qwen block
    # no dropout, padding mask, KV cache or backprop in this example
    # modern LLMs can use RoPE, RMSNorm, gated FFNs and grouped-query attention
