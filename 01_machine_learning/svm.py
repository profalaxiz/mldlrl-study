import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


"""
support vector machine (binary classification)

decision function: f(x) = w @ x + b
class labels for the scratch version: -1 and +1

SVM tries to find a separating hyperplane with a large margin
hinge loss: max(0, 1 - y*f(x))

soft margin objective:
    J = lambda/2 * ||w||**2 + mean(hinge loss)

lambda controls regularization, bias is not regularized
"""


def hinge_loss(X, y, w, b, lambda_):
    scores = X @ w + b
    margins = y * scores

    return lambda_/2 * np.sum(w**2) + np.mean(np.maximum(0, 1 - margins))


def gradient(X, y, w, b, lambda_):
    m = len(X)
    margins = y * (X @ w + b)

    # only samples inside the margin or misclassified contribute to hinge loss
    active = margins < 1

    dw = lambda_*w - X[active].T @ y[active] / m
    db = -np.sum(y[active]) / m

    return dw, db


def train(X, y, learning_rate=0.01, lambda_=0.01, epochs=2000):
    w = np.zeros(X.shape[1])
    b = 0.0

    for epoch in range(epochs):
        dw, db = gradient(X, y, w, b, lambda_)

        w -= learning_rate * dw
        b -= learning_rate * db

        if epoch % 500 == 0:
            print(f"epoch {epoch}, objective = {hinge_loss(X, y, w, b, lambda_):.4f}")

    return w, b


def predict(X, w, b):
    # map decision scores to -1 or +1
    return np.where(X @ w + b >= 0, 1, -1)


if __name__ == "__main__":
    X, y = make_moons(n_samples=400, noise=0.2, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # SVM is sensitive to feature scale
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)

    y_train_svm = 2*y_train - 1    # convert 0, 1 -> -1, +1

    # linear SVM from scratch (subgradient descent)
    lambda_ = 0.01
    w, b = train(X_norm, y_train_svm, lambda_=lambda_)

    y_pred = (predict(X_test_norm, w, b) + 1) // 2
    print(f"scratch linear SVM test accuracy: {accuracy_score(y_test, y_pred):.3f}")

    """
    sklearn uses C instead of lambda

    small C -> stronger regularization, wider margin with more violations
    large C -> weaker regularization, higher penalty for violations

    for the objective used above, C = 1 / (m*lambda)
    """

    C = 1 / (len(X_train) * lambda_)

    linear = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C))
    linear.fit(X_train, y_train)
    print(f"sklearn linear SVM test accuracy: {linear.score(X_test, y_test):.3f}")

    # kernel trick: allows nonlinear decision boundaries
    # RBF(x, x') = exp(-gamma * ||x - x'||**2)
    # small gamma -> broader influence, large gamma -> more local influence
    rbf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale"))
    rbf.fit(X_train, y_train)
    print(f"RBF SVM test accuracy: {rbf.score(X_test, y_test):.3f}")

    print(f"number of support vectors: {rbf.named_steps['svc'].n_support_}")

    # visualize the decision boundary in the original feature space
    x1, x2 = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.3, X[:, 0].max() + 0.3, 150),
        np.linspace(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3, 150)
    )

    grid = np.column_stack((x1.ravel(), x2.ravel()))

    for name, model in [("linear SVM", linear), ("RBF SVM", rbf)]:
        scores = model.decision_function(grid).reshape(x1.shape)

        plt.figure()
        plt.contourf(x1, x2, (scores >= 0).astype(int), levels=[-0.5, 0.5, 1.5], alpha=0.2)
        plt.contour(x1, x2, scores, levels=[0], colors="black")
        plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=15)
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.title(name)

    plt.show()

