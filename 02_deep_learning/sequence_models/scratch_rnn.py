import numpy as np


"""
recurrent neural network (RNN)

X: (batch_size, time_steps, input_size)

at each time step:
    z_t = x_t @ Wx + h_(t-1) @ Wh + bh
    h_t = tanh(z_t)

the same weights are used at every time step
h_t contains information from the current input and earlier steps

many-to-one: use the last hidden state for a single prediction
many-to-many: use hidden states at every step for sequence predictions
"""


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def forward(X, Wx, Wh, bh, Wy, by):
    N, T, _ = X.shape
    H = Wh.shape[0]

    # store all hidden states for backprop, including h_0 = 0
    hs = np.zeros((N, T+1, H))

    for t in range(T):
        z = X[:, t, :] @ Wx + hs[:, t] @ Wh + bh
        hs[:, t+1] = np.tanh(z)

    # many-to-one binary classifier
    Z = hs[:, -1] @ Wy + by
    A = sigmoid(Z)

    return hs, Z, A


def loss_fn(Y, Z):
    # binary cross entropy from logits, stable version for binary labels
    return np.mean(np.logaddexp(0, np.where(Y == 1, -Z, Z)))


"""
backpropagation through time (BPTT)

unroll the RNN across time and apply the chain rule backwards

gradients at each time step also depend on the next hidden state
since the same parameters are reused, sum their gradients over time

dZ_t = dH_t * (1 - h_t**2)
dH_(t-1) = dZ_t @ Wh.T
"""


def backprop(X, Y, Wx, Wh, Wy, cache):
    hs, Z, A = cache
    N, T, _ = X.shape

    # sigmoid + BCE, average across samples once
    dZ = (A - Y) / N

    dWy = hs[:, -1].T @ dZ
    dby = dZ.sum(axis=0)

    dh = dZ @ Wy.T

    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    dbh = np.zeros(Wh.shape[0])

    for t in reversed(range(T)):
        dz = dh*(1 - hs[:, t+1]**2)

        dWx += X[:, t, :].T @ dz
        dWh += hs[:, t].T @ dz
        dbh += dz.sum(axis=0)

        dh = dz @ Wh.T

    return dWx, dWh, dbh, dWy, dby


def train(X, Y, Wx, Wh, bh, Wy, by, learning_rate=0.1, epochs=500):
    params = [Wx, Wh, bh, Wy, by]

    for epoch in range(epochs):
        cache = forward(X, *params)
        loss = loss_fn(Y, cache[1])

        grads = backprop(X, Y, Wx, Wh, Wy, cache)

        # global gradient norm clipping, useful for exploding gradients
        norm = np.sqrt(sum(np.sum(g**2) for g in grads))
        scale = min(1.0, 5 / max(norm, 1e-12))

        for p, g in zip(params, grads):
            p -= learning_rate * g * scale

        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch}, loss = {loss:.4f}")

    return Wx, Wh, bh, Wy, by


def predict(X, Wx, Wh, bh, Wy, by):
    p = forward(X, Wx, Wh, bh, Wy, by)[-1]
    return (p >= 0.5).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # sequence classification: predict whether there are more 1s than -1s
    # use an odd sequence length to avoid ties
    X_train = rng.choice([-1., 1.], size=(256, 5, 1))
    Y_train = (X_train.sum(axis=1) > 0).astype(float)

    X_test = rng.choice([-1., 1.], size=(128, 5, 1))
    Y_test = (X_test.sum(axis=1) > 0).astype(float)

    H = 12

    Wx = rng.normal(0, 0.3, size=(1, H))
    Wh = rng.normal(0, 1 / np.sqrt(H), size=(H, H))
    bh = np.zeros(H)

    Wy = rng.normal(0, 1 / np.sqrt(H), size=(H, 1))
    by = np.zeros(1)

    print(f"input shape: {X_train.shape}")
    print(f"hidden states shape: {forward(X_train, Wx, Wh, bh, Wy, by)[0].shape}")

    params = train(X_train, Y_train, Wx, Wh, bh, Wy, by,
                   learning_rate=0.1, epochs=500)

    print(f"training accuracy: {np.mean(predict(X_train, *params) == Y_train):.3f}")
    print(f"test accuracy: {np.mean(predict(X_test, *params) == Y_test):.3f}")

    """
    vanishing / exploding gradients

    BPTT repeatedly multiplies by recurrent weights and activation derivatives
    simplified scalar recurrence: dh_t/dh_(t-1) = a

    over T steps, the gradient is multiplied by a**T
    """

    for a in [0.5, 1.0, 1.5]:
        print(f"gradient multiplier after 20 steps (a={a}): {a**20:.6f}")

    # clipping limits large gradients but does not solve vanishing gradients
    # LSTM and GRU introduce gates to help carry longer-term information
    # the test set is generated separately but follows the same toy rule
    # only 32 distinct input sequences exist, so train/test can share patterns
