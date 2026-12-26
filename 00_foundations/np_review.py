import numpy as np

rng = np.random.default_rng(42)

# creating arrays
a = np.array([[[1, 2, 3]],      # 3D array (layers, rows, cols)
              [[5, 6, 7]]])
b = np.array([[1, 2],
              [3, 4]])

zeros = np.zeros((3, 4))    # zeros(shape)
ones = np.ones((2, 3))
random = rng.integers(1, 10, (3, 3))    # low inclusive, high exclusive
x = np.arange(0, 10, 2)     # 10 is exclusive
y = np.linspace(0, 1, 10)  # 10 equally spaced values, includes 1

print(a)
print(b)
print(zeros)
print(ones)
print(random)
print(x)
print(y)

print(a.shape, b.shape)
print(a.ndim, b.ndim)
print(a.size, b.size)
print(a.dtype, random.dtype)


# for ML, shape (100, 20) -> 100 samples, 20 features

X_matrix = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print(X_matrix[:, 0])
print(X_matrix[0:2, :])     # 2 is exclusive
print(X_matrix[X_matrix > 4])    # boolean indexing
print(X_matrix[0:2, :] >= 5)

# reshaping and transposing
x_origin = np.array([1, 2, 3])    # shape (3,)
print(x_origin.reshape(-1, 1))   # (3, 1) col vector
print(x_origin.reshape(1, -1))   # (1, 3) row vector
print(a.flatten())    # flattens to 1d array, returns a copy
print(b.T)            # rows -> cols, cols -> rows

# slicing usually returns a view, modifying it can affect the original
X_copy = X_matrix[:, 0].copy()
X_copy[0] = 100
print(X_matrix)


c = np.array([[1, 2],
              [3, 4]])
d = np.array([[1, 2],
              [3, 4]])

# element-wise operations
print(c + d)
print(c - d)
print(c * d)
print(c / d)
print(c**2)
print(np.sqrt(c))
print(np.exp(c))
print(np.log(c))

# matrix multiplication
print(c @ d)
print(np.matmul(c, d))

# (m, n) @ (n, p) -> (m, p)

# vectorization -> perform operations on entire arrays instead of iterating
results = c**2 + 1
print(results)

# aggregations -> reduce an array along one or more axes
print(np.sum(results))
print(np.mean(results))
print(np.std(results))
print(np.min(results))
print(np.max(results))
print(np.argmax(results))    # index of max value in the flattened array
print(np.argmin(results))
print(results.mean(axis=0))  # mean of each feature (along rows)
print(results.mean(axis=1))  # mean of each sample (along cols)

"""
broadcasting -> perform operations on arrays with compatible shapes
dimensions are compared from right to left

each pair of dimensions must be equal or one of them must be 1
"""

print(X_matrix + np.array([10, 20, 30]))    # (3, 3) + (3,)
print(X_matrix + np.array([[10], [20], [30]]))    # (3, 3) + (3, 1)


# task 1:
X = np.arange(1, 25)

# 1
X_res = X.reshape(6, 4)
print(X_res)

# 2
print(X_res[:, 2].reshape(-1, 1))

# 3
print(X_res[4:, :])

# 4
# X_res[X_res > 15] = 0    -> modifies the original array
X_final = np.where(X_res > 15, 0, X_res)  # where(condition, value if true, value if false)
print(X_final)

# 5
mean_vals = X_res.mean(axis=0)
print(mean_vals)


# task 2:
A = rng.normal(50, 10, size=(10, 5))
print(f"original matrix:\n{A}")

# z-score standardization
mean = A.mean(axis=0)
std = A.std(axis=0)
std = np.where(std == 0, 1, std)    # avoid division by zero for constant features

A = (A - mean) / std

print(f"after standardization:\n{A}")
print(A.mean(axis=0))
print(A.std(axis=0))

# for ML, calculate mean and std from training data only


# task 3:
E = rng.integers(2, 10, (100, 3))
w = np.array([3, 5, 9])
b = 2

y = E @ np.array([2, 4, 8]) + 5 + rng.normal(size=100)
print(f"y shape = {y.shape}")

y_hat = E @ w + b
print(f"y_hat shape = {y_hat.shape}")

mse = np.mean((y - y_hat)**2)
print(f"MSE = {mse:.3f}")

# keep y and y_hat the same shape to avoid unwanted broadcasting


# task 4:
O = np.array([-2, -1, 0, 1, 2])

def sigmoid(x):
    x = np.asarray(x, dtype=float)
    z = np.exp(-np.abs(x))    # avoid overflow for large negative values
    return np.where(x >= 0, 1 / (1 + z), z / (1 + z))

print(sigmoid(O))


# list/dict practice
words = ["machine", "learning", "AI", "python", "neural", "network"]

# 1
length = [len(x) for x in words]
print(length)

# 2
words_updated = [x for x in words if len(x) >= 6]
print(words_updated)

# 3
upper_words = [x.upper() for x in words]
print(upper_words)

# 4
dict_words = {word: len(word) for word in words}
print(dict_words)

# 5
enum_words = {i: word for i, word in enumerate(words)}
print(enum_words)
