import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(42)

# line plot -> visualize predictions, learning curves, time series, etc.
x = np.arange(10)
y = x**2

plt.figure()
plt.plot(x, y)
plt.xlabel("x")
plt.ylabel("x²")
plt.title("Example")

# scatter plot -> visualize raw observations, outliers, actual vs predicted
X = np.array([5, 7, 8, 7, 2, 17, 2, 9, 4, 11])
Y = np.array([99, 86, 87, 88, 111, 86, 103, 87, 94, 78])

plt.figure()
plt.scatter(X, Y, c="r")
plt.title("Analysis")
plt.xlabel("X label")
plt.ylabel("Y label")


# practice
x = np.linspace(-10, 10, 100)

# 1
y = x
plt.figure()
plt.plot(x, y)
plt.xlabel("x")
plt.ylabel("y = x")

# 2
y = x**2
plt.figure()
plt.plot(x, y)
plt.xlabel("x")
plt.ylabel("y = x²")

# 3
y = 1 / (1 + np.exp(-x))
plt.figure()
plt.plot(x, y)
plt.xlabel("x")
plt.ylabel("y (sigmoid)")
plt.grid(alpha=0.3)

# 4
data = rng.normal(size=1000)
plt.figure()
plt.hist(data, bins="auto", edgecolor="white")
plt.title("Histogram of 1000 random normal numbers")
plt.xlabel("value")
plt.ylabel("frequency")

# 5
x = np.linspace(0, 10, 100)
y = 3*x + 5 + rng.normal(0, 3, size=100)

plt.figure()
plt.scatter(x, y, label="observations")
plt.plot(x, 3*x + 5, color="r", label="true line")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()

# 6: training and validation loss
# example values, not from an actual model
epochs = np.arange(1, 6)
train_loss = [0.9, 0.6, 0.4, 0.25, 0.15]
val_loss = [1.0, 0.7, 0.5, 0.55, 0.65]

plt.figure()
plt.plot(epochs, train_loss, marker="o", label="training loss")
plt.plot(epochs, val_loss, marker="o", label="validation loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()

# the validation loss starts increasing while training loss decreases
# a possible sign of overfitting

# show all figures at once
plt.show()
