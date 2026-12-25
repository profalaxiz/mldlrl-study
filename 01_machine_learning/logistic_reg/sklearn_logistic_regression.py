import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


# simple logistic regression model
X1 = np.array([[1], [2], [3], [4], [5]])
y1 = np.array([0, 0, 0, 1, 1])

model1 = LogisticRegression()
model1.fit(X1, y1)

print(f"w = {model1.coef_}, b = {model1.intercept_}")

"""
predict(): returns the predicted class
predict_proba(): returns the probability of each class

for binary classification:
    P(class 0) = 1 - P(class 1)
"""

print(f"class prediction for x = 2.5: {model1.predict([[2.5]])}")
print(f"probabilities: {model1.predict_proba([[2.5]])}")


# logistic regression with multiple features
X2 = np.array([[1003, 2133, 321],
               [4321, 3214, 1999],
               [2343, 1823, 1230]])

y2 = np.array([0, 1, 1])

"""
logistic regression can also benefit from feature scaling

using a pipeline makes sure that new inputs are
transformed using the same mean and std deviation
as the training data
"""

model2 = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

model2.fit(X2, y2)

x_new = np.array([[3000, 2500, 1500]])

print(f"class prediction: {model2.predict(x_new)}")
print(f"probabilities: {model2.predict_proba(x_new)}")


"""
regularization in logistic regression

sklearn uses C, which is the inverse of
regularization strength

small C: stronger regularization
large C: weaker regularization

unlike lambda, increasing C reduces regularization
"""

C_values = [0.01, 0.1, 1, 10, 100]

for C in C_values:
    model = LogisticRegression(C=C)
    model.fit(X1, y1)

    print(f"C = {C}, w = {model.coef_}, b = {model.intercept_}")
