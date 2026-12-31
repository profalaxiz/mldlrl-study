import numpy as np
import matplotlib.pyplot as plt


"""
positional encoding

token embeddings alone do not tell the model where a token appears
self-attention without position information or masks is permutation equivariant

sinusoidal positional encoding:
    PE(pos, 2i)   = sin(pos / 10000**(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000**(2i/d_model))

different dimensions use different frequencies
the positional vectors are added to the token embeddings
"""


def positional_encoding(T, d_model):
    pos = np.arange(T).reshape(-1, 1)    # (T, 1)
    i = np.arange(0, d_model, 2)         # even dimensions
    angles = pos / (10000.0**(i / d_model))

    PE = np.zeros((T, d_model))
    PE[:, 0::2] = np.sin(angles)
    PE[:, 1::2] = np.cos(angles[:, :d_model//2])    # also works for odd d_model

    return PE


"""
rotary positional embeddings (RoPE)

instead of adding a positional vector to the input embeddings,
rotate pairs of dimensions in Q and K according to their position

for a pair (a, b):
    a_new = a*cos(theta) - b*sin(theta)
    b_new = a*sin(theta) + b*cos(theta)

theta = position * frequency

because different positions have different rotations,
the dot product between Q and K depends on their relative position
"""


def rope(X, positions, base=10000.0):
    # X: (T, D), D must be even, one attention head here
    D = X.shape[-1]

    if D % 2 != 0:
        raise ValueError("RoPE needs an even head dimension")

    freq = 1 / base**(np.arange(0, D, 2) / D)
    theta = np.asarray(positions).reshape(-1, 1)*freq

    a = X[:, 0::2]
    b = X[:, 1::2]

    X_rot = np.zeros_like(X, dtype=float)
    X_rot[:, 0::2] = a*np.cos(theta) - b*np.sin(theta)
    X_rot[:, 1::2] = a*np.sin(theta) + b*np.cos(theta)

    return X_rot


if __name__ == "__main__":
    T = 6
    d_model = 8

    PE = positional_encoding(T, d_model)

    print(f"positional encoding shape: {PE.shape}")
    print(f"position 0: {PE[0]}")
    print(f"position 1: {np.round(PE[1], 3)}")

    # token embeddings + positional encoding
    rng = np.random.default_rng(42)

    tokens = np.array([2, 5, 2, 7, 3, 1])
    E = rng.normal(size=(10, d_model))
    X = E[tokens]

    print(f"same token before position encoding: {np.allclose(X[0], X[2])}")

    X_pos = X + PE

    print(f"same token after position encoding: {np.allclose(X_pos[0], X_pos[2])}")

    # learned absolute positions use a trainable matrix instead of sin/cos
    learned_PE = rng.normal(0, 0.02, size=(32, d_model))
    X_learned = X + learned_PE[:T]

    print(f"learned position example: {X_learned.shape}")


    # RoPE example: apply it to queries and keys, not directly to V
    Q = rng.normal(size=(T, d_model))
    K = rng.normal(size=(T, d_model))

    Q_rot = rope(Q, np.arange(T))
    K_rot = rope(K, np.arange(T))

    print(f"RoPE preserves vector norms: {np.allclose(np.linalg.norm(Q, axis=1), np.linalg.norm(Q_rot, axis=1))}")

    # shift both positions by the same amount, relative distance stays the same
    Q_shifted = rope(Q, np.arange(T) + 5)
    K_shifted = rope(K, np.arange(T) + 5)

    print(f"same attention scores after common position shift: {np.allclose(Q_rot @ K_rot.T, Q_shifted @ K_shifted.T)}")

    # this example rotates adjacent pairs
    # some model implementations use a different pairing/layout

    plt.figure(figsize=(8, 4))
    plt.imshow(positional_encoding(50, 32), aspect="auto", cmap="coolwarm")
    plt.xlabel("embedding dimension")
    plt.ylabel("position")
    plt.title("sinusoidal positional encoding")
    plt.colorbar()
    plt.show()
