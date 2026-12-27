import numpy as np

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


"""
random forest

1. create bootstrap samples (sampling with replacement)
2. train one decision tree for each sample
3. at every split, consider a random subset of features
4. combine the predictions of all trees

bagging reduces variance by averaging models
random feature selection reduces correlation between trees
"""


# basic forest implementation using sklearn decision trees
# each tree does its own random feature selection at each split
def train_forest(X, y, n_trees=50, max_depth=None, seed=42):
    rng = np.random.default_rng(seed)
    trees = []
    m = len(X)

    for i in range(n_trees):
        # select m training samples with replacement
        indices = rng.integers(0, m, size=m)

        tree = DecisionTreeClassifier(
            max_depth=max_depth,
            max_features="sqrt",
            random_state=int(rng.integers(0, 2**31 - 1))
        )

        tree.fit(X[indices], y[indices])
        trees.append(tree)

    return trees


def predict(X, trees):
    # hard voting: each tree predicts one class
    all_predictions = np.array([tree.predict(X) for tree in trees])

    predictions = []

    for i in range(len(X)):
        classes, counts = np.unique(all_predictions[:, i], return_counts=True)
        predictions.append(classes[np.argmax(counts)])

    return np.array(predictions)


if __name__ == "__main__":
    X, y = make_classification(
        n_samples=600,
        n_features=8,
        n_informative=4,
        n_redundant=2,
        random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # bootstrap example
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(X_train), size=len(X_train))

    print(f"bootstrap sample size: {len(indices)}")
    print(f"unique samples: {len(np.unique(indices))}")

    # samples not selected for a particular tree are out-of-bag samples
    oob_indices = np.setdiff1d(np.arange(len(X_train)), indices)
    print(f"out-of-bag samples: {len(oob_indices)}")

    # single decision tree
    tree = DecisionTreeClassifier(random_state=42)
    tree.fit(X_train, y_train)
    print(f"single tree training accuracy: {tree.score(X_train, y_train):.3f}")
    print(f"single tree test accuracy: {tree.score(X_test, y_test):.3f}")

    # forest with manual bootstrapping and voting
    trees = train_forest(X_train, y_train, n_trees=50)
    predictions = predict(X_test, trees)
    print(f"manual forest test accuracy: {accuracy_score(y_test, predictions):.3f}")

    # sklearn random forest
    forest = RandomForestClassifier(
        n_estimators=50,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=42
    )

    forest.fit(X_train, y_train)

    print(f"sklearn forest training accuracy: {forest.score(X_train, y_train):.3f}")
    print(f"sklearn forest test accuracy: {forest.score(X_test, y_test):.3f}")
    print(f"out-of-bag accuracy: {forest.oob_score_:.3f}")
    print(f"feature importances: {forest.feature_importances_}")

    # sklearn averages class probabilities instead of using hard votes
    print(f"probabilities for first 3 samples:\n{forest.predict_proba(X_test[:3])}")

    
