import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, SGDRegressor, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error


# simple linear regression model
X1 = np.array([[1], [2], [3], [4]])
y1 = np.array([300, 500, 700, 900])

model1 = LinearRegression()
model1.fit(X1, y1)

print(f"w = {model1.coef_}, b = {model1.intercept_}")
print(f"prediction for x = 5: {model1.predict([[5]])}")


# multiple linear regression using SGD
train_x = np.array([[1003, 2133, 321],
                    [4321, 3214, 1999],
                    [2343, 1823, 1230]])

train_y = np.array([42, 21, 19])

# z-score normalization
"""
linear regression trained with gradient-based optimization
can benefit greatly from scaling

standardization: z = (x - mean) / std deviation
features become centered around mean = 0 and std dev = 1
"""

scaler = StandardScaler()
X_norm = scaler.fit_transform(train_x)

"""
fit_transform():
    fit: learn the mean and std deviation from training data
    transform: use them to scale training data

transform():
    do not fit again, used with validation and test data
"""

sgd = SGDRegressor(max_iter=1000, random_state=42)
sgd.fit(X_norm, train_y)

print(f"number of iterations: {sgd.n_iter_}")
print(f"SGD update counter: {sgd.t_}")

w = sgd.coef_
b = sgd.intercept_

print(f"parameters after SGD: w = {w}, b = {b}")

y_pred = sgd.predict(X_norm)

print(f"target values: {train_y}")
print(f"predictions: {np.array2string(y_pred, precision=2)}")

# training score, not an estimate of generalization
print(f"training R² score: {sgd.score(X_norm, train_y):.3f}")


"""
model evaluation and selection
"""

np.random.seed(42)

X2 = np.linspace(0, 10, 100).reshape(-1, 1)
y2 = 1 + 2 * X2[:, 0] - 0.5 * X2[:, 0]**2 + np.random.randn(100) * 2

"""
split data into train/validation/test sets

training set: used to fit model parameters w, b
validation set: used to choose hyperparameters
                (polynomial degree, lambda)
test set: only used at the end to estimate final model performance
"""

X_train, X_temp, y_train, y_temp = train_test_split(
    X2, y2, test_size=0.4, random_state=42
)

X_cv, X_test, y_cv, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print(f"\ntotal samples: {len(X2)}")
print(f"training samples: {len(X_train)}")
print(f"validation samples: {len(X_cv)}")
print(f"test samples: {len(X_test)}")


"""
calculating error of a regression model

for model evaluation, calculate prediction error
without including the regularization term

MSE = mean((yhat - y)**2)
"""

def regression_error(model, X, y):
    yhat = model.predict(X)
    return mean_squared_error(y, yhat)


model2 = LinearRegression()
model2.fit(X_train, y_train)

train_error = regression_error(model2, X_train, y_train)
cv_error = regression_error(model2, X_cv, y_cv)

print(f"training error: {train_error:.3f}")
print(f"validation error: {cv_error:.3f}")


"""
choosing optimal polynomial degree

degree too small: model may underfit -> high bias
degree too large: model may overfit -> high variance

choose the degree with the lowest validation error
"""

max_degree = 9

err_train = np.zeros(max_degree)
err_cv = np.zeros(max_degree)

for degree in range(1, max_degree + 1):
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )

    model.fit(X_train, y_train)

    err_train[degree - 1] = regression_error(model, X_train, y_train)
    err_cv[degree - 1] = regression_error(model, X_cv, y_cv)

optimal_degree = np.argmin(err_cv) + 1

print(f"optimal polynomial degree: {optimal_degree}")
print(f"lowest validation error: {err_cv[optimal_degree - 1]:.3f}")

degrees = np.arange(1, max_degree + 1)

plt.figure()
plt.plot(degrees, err_train, marker="o", label="training error")
plt.plot(degrees, err_cv, marker="o", label="validation error")
plt.xlabel("polynomial degree")
plt.ylabel("MSE (error)")
plt.legend()


"""
tuning regularization lambda

ridge regression uses L2 regularization
lambda in sklearn is "alpha"

small alpha: weak regularization, may lead to overfitting
large alpha: strong regularization, weights are pushed
             toward 0, may lead to underfitting

choose alpha using validation error
"""

lambda_range = np.array([
    0.0,
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1,
    10,
    100
])

num_steps = len(lambda_range)

err_train_reg = np.zeros(num_steps)
err_cv_reg = np.zeros(num_steps)

for i in range(num_steps):
    lambda_ = lambda_range[i]

    # alpha = 0 means no regularization
    regressor = LinearRegression() if lambda_ == 0 else Ridge(alpha=lambda_)

    model = make_pipeline(
        PolynomialFeatures(degree=optimal_degree, include_bias=False),
        StandardScaler(),
        regressor
    )

    model.fit(X_train, y_train)

    err_train_reg[i] = regression_error(model, X_train, y_train)
    err_cv_reg[i] = regression_error(model, X_cv, y_cv)

optimal_reg_idx = np.argmin(err_cv_reg)
optimal_lambda = lambda_range[optimal_reg_idx]

print(f"optimal lambda: {optimal_lambda}")
print(f"lowest validation error: {err_cv_reg[optimal_reg_idx]:.3f}")


"""
learning curve: increasing training set size

another diagnostic is to train the same model using
increasing amounts of training data

if adding more training data keeps reducing validation error,
more data may help

usually:
    training error increases as training set gets larger
    validation error decreases as training set gets larger
"""

train_sizes = np.arange(10, len(X_train) + 1, 5)

err_train_size = np.zeros(len(train_sizes))
err_cv_size = np.zeros(len(train_sizes))

# shuffle first so that progressively larger subsets are random
rng = np.random.default_rng(42)
indices = rng.permutation(len(X_train))

X_train_shuffled = X_train[indices]
y_train_shuffled = y_train[indices]

for i, size in enumerate(train_sizes):
    X_subset = X_train_shuffled[:size]
    y_subset = y_train_shuffled[:size]

    regressor = LinearRegression() if optimal_lambda == 0 else Ridge(alpha=optimal_lambda)

    model = make_pipeline(
        PolynomialFeatures(degree=optimal_degree, include_bias=False),
        StandardScaler(),
        regressor
    )

    model.fit(X_subset, y_subset)

    err_train_size[i] = regression_error(model, X_subset, y_subset)
    err_cv_size[i] = regression_error(model, X_cv, y_cv)

plt.figure()
plt.plot(train_sizes, err_train_size, marker="o", label="training error")
plt.plot(train_sizes, err_cv_size, marker="o", label="validation error")
plt.xlabel("training set size")
plt.ylabel("MSE (error)")
plt.legend()


"""
training final model and evaluating test error

after degree and lambda have been selected, combine
the training and validation sets to train the final model

!do not use test error to choose degree or lambda!
"""

X_final = np.concatenate((X_train, X_cv))
y_final = np.concatenate((y_train, y_cv))

regressor = LinearRegression() if optimal_lambda == 0 else Ridge(alpha=optimal_lambda)

final_model = make_pipeline(
    PolynomialFeatures(degree=optimal_degree, include_bias=False),
    StandardScaler(),
    regressor
)

final_model.fit(X_final, y_final)

test_error = regression_error(final_model, X_test, y_test)

print(f"final test error: {test_error:.3f}")

plt.show()
