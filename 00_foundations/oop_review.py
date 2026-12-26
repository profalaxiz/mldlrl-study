import numpy as np

rng = np.random.default_rng(42)

# task 1
class Dataset:
    def __init__(self, x, y):
        self.x = np.asarray(x)
        self.y = np.asarray(y)

        if self.x.ndim != 2:
            raise ValueError("x must have shape (samples, features)")

        if self.y.ndim == 0 or self.x.shape[0] != self.y.shape[0]:
            raise ValueError("x and y must have the same number of samples")

    def num_samples(self):
        return self.x.shape[0]

    def num_features(self):
        return self.x.shape[1]

    def get_sample(self, i):
        return self.x[i], self.y[i]


X = rng.normal(size=(100, 5))
Y = rng.normal(size=100)

dataset = Dataset(X, Y)

print(dataset.num_samples())
print(dataset.num_features())
print(dataset.get_sample(0))


# task 2
class LinearModel:
    def __init__(self, weights, bias):
        self.w = np.asarray(weights)
        self.b = bias

    def predict(self, x):
        return np.asarray(x) @ self.w + self.b

    def mse(self, x, y):
        y_hat = self.predict(x)
        y = np.asarray(y)
        if y.shape != y_hat.shape:
            raise ValueError("y and predictions must have the same shape")
        return np.mean((y - y_hat)**2)


w = rng.integers(1, 4, size=5)
b = 2

model = LinearModel(w, b)

# predicting one sample
print(model.predict(X[0]))

# predicting all samples, (100, 5) @ (5,) -> (100,)
predictions = model.predict(X)

print(predictions[:5])
print(f"prediction shape = {predictions.shape}")
print(f"MSE = {model.mse(X, Y):.3f}")

