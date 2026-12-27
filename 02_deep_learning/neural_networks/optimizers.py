import numpy as np
import matplotlib.pyplot as plt


# simple quadratic function to compare optimization methods
# minimum is at w = [0, 0], gradients along w[1] are steeper
def loss(w):
    return 0.5 * (w[0]**2 + 10*w[1]**2)


def gradient(w):
    return np.array([w[0], 10*w[1]])


"""
gradient descent:
    w = w - learning_rate * grad

SGD uses a randomly sampled example or mini batch to estimate grad
here the gradient is exact, so the example uses full gradient descent
"""


def sgd(w, grad, learning_rate):
    return w - learning_rate * grad


"""
momentum:
    v = beta*v + grad
    w = w - learning_rate*v

keeps a running direction of previous gradients
this version does not multiply grad by (1-beta)
"""


def momentum(w, grad, v, learning_rate, beta=0.9):
    v = beta*v + grad
    w = w - learning_rate*v
    return w, v


"""
RMSProp:
    s = beta*s + (1-beta)*grad**2
    w = w - learning_rate*grad / (sqrt(s) + eps)

adapts the step size for each parameter
"""


def rmsprop(w, grad, s, learning_rate, beta=0.9, eps=1e-8):
    s = beta*s + (1-beta)*grad**2
    w = w - learning_rate*grad / (np.sqrt(s) + eps)
    return w, s


"""
Adam:
    m -> moving average of gradients
    v -> moving average of squared gradients

bias correction is needed because m and v start at 0
t starts from 1, not 0
"""


def adam(w, grad, m, v, t, learning_rate, beta1=0.9, beta2=0.999, eps=1e-8):
    m = beta1*m + (1-beta1)*grad
    v = beta2*v + (1-beta2)*grad**2

    m_hat = m / (1 - beta1**t)
    v_hat = v / (1 - beta2**t)

    w = w - learning_rate*m_hat / (np.sqrt(v_hat) + eps)
    return w, m, v


if __name__ == "__main__":
    w_init = np.array([4.0, -3.0])
    learning_rate = 0.03
    iterations = 200

    # same starting point and learning rate for each method
    methods = ["sgd", "momentum", "rmsprop", "adam"]
    plt.figure()

    for method in methods:
        w = w_init.copy()
        m = np.zeros_like(w)
        v = np.zeros_like(w)
        errors = [loss(w)]

        for t in range(1, iterations + 1):
            grad = gradient(w)

            if method == "sgd":
                w = sgd(w, grad, learning_rate)
            elif method == "momentum":
                w, v = momentum(w, grad, v, learning_rate)
            elif method == "rmsprop":
                w, v = rmsprop(w, grad, v, learning_rate)
            else:
                w, m, v = adam(w, grad, m, v, t, learning_rate)

            errors.append(loss(w))

        print(f"{method}: w = {w}, loss = {loss(w):.6f}")
        plt.plot(np.arange(len(errors)), errors, label=method)

    plt.xlabel("iteration")
    plt.ylabel("loss")
    plt.legend()
    plt.show()

