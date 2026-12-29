import numpy as np


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


"""
LSTM (long short-term memory)

vanilla RNN: one hidden state h
LSTM: hidden state h + cell state c

i: input gate, how much new information to write
f: forget gate, how much old cell state to retain
g: candidate cell values
o: output gate, how much of the cell state to expose

c_t = f * c_prev + i * g
h_t = o * tanh(c_t)

instead of 4 separate matrix multiplications for each input,
combine the weights into matrices with 4*H columns
"""


def lstm_cell(x, h, c, Wx, Wh, b):
    Z = x @ Wx + h @ Wh + b
    zi, zf, zg, zo = np.split(Z, 4, axis=1)

    i = sigmoid(zi)
    f = sigmoid(zf)
    g = np.tanh(zg)
    o = sigmoid(zo)

    c = f*c + i*g
    h = o*np.tanh(c)

    return h, c, (i, f, g, o)


def lstm_forward(X, Wx, Wh, b):
    N, T, _ = X.shape
    H = Wh.shape[0]

    h = np.zeros((N, H))
    c = np.zeros((N, H))

    hs = []
    cs = []

    for t in range(T):
        h, c, gates = lstm_cell(X[:, t], h, c, Wx, Wh, b)
        hs.append(h)
        cs.append(c)

    # one hidden state and cell state per time step
    return np.stack(hs, axis=1), np.stack(cs, axis=1)


"""
GRU (gated recurrent unit)

only uses a hidden state, no separate cell state

z: update gate, how much of the old hidden state to keep
r: reset gate, how much old information to use in the candidate
n: candidate hidden state

n = tanh(x @ Wxn + r * (h_prev @ Whn) + bn)
h_t = z * h_prev + (1 - z) * n

this uses the PyTorch-style update convention
some textbooks define the update gate the other way around
biases are simplified here (one bias vector for the input terms)
"""


def gru_cell(x, h, Wx, Wh, b):
    Xz, Xr, Xn = np.split(x @ Wx + b, 3, axis=1)
    Hz, Hr, Hn = np.split(h @ Wh, 3, axis=1)

    z = sigmoid(Xz + Hz)
    r = sigmoid(Xr + Hr)

    n = np.tanh(Xn + r*Hn)
    h = z*h + (1 - z)*n

    return h, (z, r, n)


def gru_forward(X, Wx, Wh, b):
    N, T, _ = X.shape
    H = Wh.shape[0]

    h = np.zeros((N, H))
    hs = []

    for t in range(T):
        h, gates = gru_cell(X[:, t], h, Wx, Wh, b)
        hs.append(h)

    return np.stack(hs, axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    N = 2    # batch size
    T = 5    # sequence length
    D = 3    # input features
    H = 4    # hidden size

    X = rng.normal(size=(N, T, D))

    # LSTM: 4 gates/candidate values per hidden unit
    Wx = rng.normal(0, 0.2, size=(D, 4*H))
    Wh = rng.normal(0, 0.2, size=(H, 4*H))
    b = np.zeros(4*H)

    # a positive initial forget bias encourages retention
    b[H:2*H] = 1

    hs, cs = lstm_forward(X, Wx, Wh, b)

    print(f"LSTM input shape: {X.shape}")
    print(f"LSTM hidden states: {hs.shape}")
    print(f"LSTM cell states: {cs.shape}")
    print(f"LSTM final hidden state:\n{hs[:, -1]}")
    print(f"LSTM parameters: {Wx.size + Wh.size + b.size}")

    h, c, (i, f, g, o) = lstm_cell(X[:, 0], np.zeros((N, H)), np.zeros((N, H)), Wx, Wh, b)
    print(f"forget gate at first step:\n{f}")

    # GRU: 3 gates/candidate values per hidden unit
    Wx = rng.normal(0, 0.2, size=(D, 3*H))
    Wh = rng.normal(0, 0.2, size=(H, 3*H))
    b = np.zeros(3*H)

    hs = gru_forward(X, Wx, Wh, b)

    print(f"GRU hidden states: {hs.shape}")
    print(f"GRU final hidden state:\n{hs[:, -1]}")
    print(f"GRU parameters: {Wx.size + Wh.size + b.size}")


    # how the LSTM cell state can retain information
    # assume no new information is written (i*g = 0)
    # c_t = f*c_prev, keeping the forget gate constant
    for f in [0.5, 0.9, 0.99]:
        c = 1.0

        for t in range(20):
            c = f*c

        print(f"cell state after 20 steps (f={f}): {c:.6f}")

    # in a real LSTM, the gates change every step
    # additive updates to the cell state can help preserve gradients
    # but LSTMs and GRUs do not completely eliminate gradient problems


    # optional PyTorch version (different random weights)
    try:
        import torch
        from torch import nn
    except ImportError:
        print("install pytorch to run the framework examples")
    else:
        torch.manual_seed(42)

        X_torch = torch.tensor(X, dtype=torch.float32)

        lstm = nn.LSTM(input_size=D, hidden_size=H, batch_first=True)
        gru = nn.GRU(input_size=D, hidden_size=H, batch_first=True)

        output, (h_n, c_n) = lstm(X_torch)

        print(f"pytorch LSTM output: {output.shape}")
        print(f"pytorch LSTM final h: {h_n.shape}")
        print(f"pytorch LSTM final c: {c_n.shape}")

        output, h_n = gru(X_torch)

        print(f"pytorch GRU output: {output.shape}")
        print(f"pytorch GRU final h: {h_n.shape}")

        # batch_first only changes the input/output layout
        # final h and c still have shape (num_layers, N, H) here

    # from-scratch examples cover forward propagation only
    # framework layers support BPTT and training through autograd
