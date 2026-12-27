import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score


"""
decision tree (classification)

split a dataset into smaller subsets based on feature values
at each node choose the feature and threshold that give the
largest reduction in impurity

Gini = 1 - sum(p_k**2)
entropy = -sum(p_k * log2(p_k))

a pure node contains samples from only one class
"""


def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1 - np.sum(p**2)


def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return -np.sum(p * np.log2(p))


def information_gain(y, y_left, y_right):
    # weighted impurity of the children, using Gini here
    m = len(y)
    return gini(y) - (len(y_left)*gini(y_left) + len(y_right)*gini(y_right)) / m


def best_split(X, y, min_samples_leaf=1):
    max_gain = 0
    best_feature = None
    best_threshold = None

    for j in range(X.shape[1]):
        values = np.unique(X[:, j])

        # thresholds between consecutive unique feature values
        thresholds = (values[:-1] + values[1:]) / 2

        for threshold in thresholds:
            left = X[:, j] <= threshold
            right = ~left

            if left.sum() < min_samples_leaf or right.sum() < min_samples_leaf:
                continue

            gain = information_gain(y, y[left], y[right])

            if gain > max_gain:
                max_gain = gain
                best_feature = j
                best_threshold = threshold

    return best_feature, best_threshold


# simple recursive tree, each node is stored as a dictionary
def build_tree(X, y, depth=0, max_depth=3, min_samples_leaf=1):
    classes, counts = np.unique(y, return_counts=True)
    majority_class = classes[np.argmax(counts)]

    # stopping conditions
    if depth >= max_depth or len(classes) == 1 or len(y) < 2*min_samples_leaf:
        return {"class": majority_class}

    feature, threshold = best_split(X, y, min_samples_leaf)

    # no useful split found
    if feature is None:
        return {"class": majority_class}

    left = X[:, feature] <= threshold
    right = ~left

    return {
        "feature": feature,
        "threshold": threshold,
        "left": build_tree(X[left], y[left], depth+1, max_depth, min_samples_leaf),
        "right": build_tree(X[right], y[right], depth+1, max_depth, min_samples_leaf)
    }


def predict_one(x, tree):
    if "class" in tree:
        return tree["class"]

    if x[tree["feature"]] <= tree["threshold"]:
        return predict_one(x, tree["left"])

    return predict_one(x, tree["right"])


def predict(X, tree):
    return np.array([predict_one(x, tree) for x in X])


if __name__ == "__main__":
    # example of impurity
    y = np.array([0, 0, 1, 1])
    print(f"Gini: {gini(y):.3f}")
    print(f"entropy: {entropy(y):.3f}")

    X, y = make_moons(n_samples=300, noise=0.25, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # from scratch
    tree = build_tree(X_train, y_train, max_depth=4, min_samples_leaf=3)
    predictions = predict(X_test, tree)

    print(f"scratch tree training accuracy: {accuracy_score(y_train, predict(X_train, tree)):.3f}")
    print(f"scratch tree test accuracy: {accuracy_score(y_test, predictions):.3f}")

    # sklearn version
    model = DecisionTreeClassifier(
        criterion="gini", max_depth=4, min_samples_leaf=3, random_state=42
    )
    model.fit(X_train, y_train)

    print(f"sklearn tree test accuracy: {model.score(X_test, y_test):.3f}")
    print(f"feature importances: {model.feature_importances_}")

    # deeper trees can fit the training data too closely
    deep_tree = DecisionTreeClassifier(random_state=42)
    deep_tree.fit(X_train, y_train)

    print(f"unrestricted tree training accuracy: {deep_tree.score(X_train, y_train):.3f}")
    print(f"unrestricted tree test accuracy: {deep_tree.score(X_test, y_test):.3f}")

    plt.figure(figsize=(12, 6))
    plot_tree(model, feature_names=["x1", "x2"], class_names=["0", "1"], filled=True)
    plt.show()

