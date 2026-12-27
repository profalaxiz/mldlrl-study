import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (VotingClassifier, BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier)


"""
ensemble learning -> combine several models to get a prediction

voting: combine predictions from different models
bagging: train models independently on resampled training data
boosting: train models sequentially to improve on previous mistakes
stacking: train another model to combine the base model predictions
"""


if __name__ == "__main__":
    X, y = make_classification(
        n_samples=800,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # base models: scale only for algorithms that benefit from it
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    tree = DecisionTreeClassifier(max_depth=4, random_state=42)

    estimators = [
        ("lr", lr),
        ("knn", knn),
        ("tree", tree)
    ]

    """
    hard voting: majority of predicted classes
    soft voting: argmax of averaged class probabilities

    for soft voting, each model needs predict_proba()
    """

    hard = VotingClassifier(estimators=estimators, voting="hard")
    soft = VotingClassifier(estimators=estimators, voting="soft")

    """
    bagging: bootstrap aggregating
    random forest: bagging + random feature selection at every split
    """

    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=50,
        bootstrap=True,
        random_state=42
    )

    forest = RandomForestClassifier(
        n_estimators=50, max_features="sqrt", random_state=42
    )

    """
    AdaBoost:
        increase the influence of samples classified incorrectly

    gradient boosting:
        add weak learners that fit the negative gradient of the loss
        (residuals for squared error regression)

    small learning rate usually needs more estimators
    """

    adaboost = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=50, learning_rate=0.5, random_state=42
    )

    gradient_boost = GradientBoostingClassifier(
        n_estimators=50, learning_rate=0.1, max_depth=2, random_state=42
    )

    """
    stacking:
        use out-of-fold predictions from the base models as features
        to train the final estimator

    do not train the meta-model on predictions made by base models
    on the same samples they were fitted on
    """

    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5
    )

    models = [
        ("logistic regression", lr),
        ("KNN", knn),
        ("decision tree", tree),
        ("hard voting", hard),
        ("soft voting", soft),
        ("bagging", bagging),
        ("random forest", forest),
        ("AdaBoost", adaboost),
        ("gradient boosting", gradient_boost),
        ("stacking", stacking)
    ]

    train_scores = []
    test_scores = []

    for name, model in models:
        model.fit(X_train, y_train)

        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)

        train_scores.append(train_acc)
        test_scores.append(test_acc)

        print(f"{name}: train = {train_acc:.3f}, test = {test_acc:.3f}")

    # compare all models on the same fixed split
    positions = np.arange(len(models))
    plt.figure(figsize=(12, 5))
    plt.bar(positions - 0.2, train_scores, width=0.4, label="training accuracy")
    plt.bar(positions + 0.2, test_scores, width=0.4, label="test accuracy")
    plt.xticks(positions, [name for name, _ in models], rotation=40, ha="right")
    plt.ylabel("accuracy")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.show()

    
# ensembles often improve performance but not always
# avoid choosing the final model using test accuracy
# for model selection use validation or cross validation instead
