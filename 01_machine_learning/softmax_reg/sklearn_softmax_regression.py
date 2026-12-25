import numpy as np

from sklearn.linear_model import LogisticRegression


# simple softmax regression model
X = np.array([
    [1.0, 2.0],
    [1.5, 1.8],
    [2.0, 1.0],
    [5.0, 8.0],
    [6.0, 9.0],
    [7.0, 8.0],
    [8.0, 2.0],
    [9.0, 3.0],
    [8.0, 4.0]
])

y = np.array([0, 0, 0,
              1, 1, 1,
              2, 2, 2])

"""
softmax regression is an extension of logistic regression
to more than two classes

each class has its own weights and bias

z_k = w_k * x + b_k

P(y = k | x) = exp(z_k) / sum(exp(z_j))

the sum of all class probabilities is equal to 1
"""

K = len(np.unique(y))

# sklearn uses LogisticRegression for softmax regression
model = LogisticRegression(solver="lbfgs", max_iter=1000)

model.fit(X, y)

print(f"number of classes: {K}")
print(f"classes: {model.classes_}")
print(f"w = {model.coef_}, b = {model.intercept_}")

print(f"shape of w: {model.coef_.shape}")
print(f"shape of b: {model.intercept_.shape}")


# predicting the class of a new sample
x_new = np.array([[8.0, 2.0]])

y_pred = model.predict(x_new)
probabilities = model.predict_proba(x_new)

print(f"class prediction for {x_new}: {y_pred}")
print(f"probabilities: {probabilities}")
print(f"sum of probabilities: {np.sum(probabilities)}")


"""
predict() chooses the class with the highest probability

the columns in predict_proba() correspond to
the class order in model.classes_
"""

predicted_class = model.classes_[np.argmax(probabilities[0])]

print(f"predicted class using argmax: {predicted_class}")


# predicting several samples
X_new = np.array([
    [1.5, 2.0],
    [6.0, 8.0],
    [9.0, 2.0]
])

print(f"class predictions: {model.predict(X_new)}")
print(f"probabilities:\n{model.predict_proba(X_new)}")
