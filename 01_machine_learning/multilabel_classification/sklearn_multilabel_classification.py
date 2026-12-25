import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier


"""
multiclass vs multilabel classification

multiclass:
    each sample belongs to exactly one class

multilabel:
    each sample can belong to multiple classes at the same time

example:
    [1, 0, 1] means the sample belongs to labels 0 and 2
"""

X = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [2, 2],
    [4, 1],
    [4, 2],
    [4, 4],
    [2, 4]
])

y = np.array([
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 0],
    [1, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0]
])

"""
one binary logistic regression model for each label

unlike softmax regression, the labels are not
mutually exclusive

MultiOutputClassifier trains an independent model
for each output column
"""

model = MultiOutputClassifier(LogisticRegression())

model.fit(X, y)

print(f"number of labels: {y.shape[1]}")
print(f"number of models: {len(model.estimators_)}")


# parameters of each binary classifier
for i, classifier in enumerate(model.estimators_):
    print(f"label {i}:")
    print(f"w = {classifier.coef_}, b = {classifier.intercept_}")


# predicting labels for a new sample
x_new = np.array([[5, 5]])

y_pred = model.predict(x_new)

print(f"input: {x_new}")
print(f"predicted labels: {y_pred}")


"""
predict_proba() returns a list of arrays

each array contains the probabilities for one label:
[P(label = 0), P(label = 1)]
"""

probabilities = model.predict_proba(x_new)

for i, p in enumerate(probabilities):
    print(f"label {i}: {p[0]}")

# probability that each label is present
label_probs = np.array([p[0, 1] for p in probabilities])

print(f"label probabilities: {label_probs}")


"""
each label can be predicted independently using a threshold

unlike softmax, the probabilities of different labels
do not have to sum to 1
"""

threshold = 0.5

predicted_labels = (label_probs > threshold).astype(int)

print(f"predicted labels using threshold: {predicted_labels}")
