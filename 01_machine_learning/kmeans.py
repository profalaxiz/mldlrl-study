import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


"""
K-means clustering (unsupervised learning)

1. randomly initialize K centroids
2. assign each sample to its nearest centroid
3. move each centroid to the mean of its assigned samples
4. repeat until convergence

objective (inertia):
    J = sum(||x_i - centroid_of_x_i||**2)

K must be chosen beforehand
"""


def assign_clusters(X, centroids):
    # broadcast: (m, 1, n) - (1, K, n) -> (m, K, n)
    distances = np.sum((X[:, None, :] - centroids[None, :, :])**2, axis=2)

    labels = np.argmin(distances, axis=1)
    return labels, distances


def kmeans(X, K, max_iter=100, tol=1e-4, seed=42):
    if not 1 <= K <= len(X):
        raise ValueError("K must be between 1 and number of samples")

    rng = np.random.default_rng(seed)

    indices = rng.choice(len(X), size=K, replace=False)
    centroids = X[indices].astype(float).copy()

    for i in range(max_iter):
        labels, distances = assign_clusters(X, centroids)

        new_centroids = centroids.copy()
        farthest = np.argsort(distances.min(axis=1))[::-1]
        empty_count = 0

        for j in range(K):
            cluster = X[labels == j]

            if len(cluster) > 0:
                new_centroids[j] = cluster.mean(axis=0)
            else:
                # empty cluster -> reinitialize using a distant sample
                new_centroids[j] = X[farthest[empty_count]]
                empty_count += 1

        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids

        if shift < tol:
            break

    # recompute assignments using the final centroids
    labels, distances = assign_clusters(X, centroids)
    inertia = distances[np.arange(len(X)), labels].sum()

    return centroids, labels, inertia


if __name__ == "__main__":
    X, y = make_blobs(
        n_samples=300,
        centers=[[-4, 2], [0, -2], [4, 3]],
        cluster_std=0.8,
        random_state=42
    )

    # from scratch (one random initialization)
    K = 3
    centroids, labels, inertia = kmeans(X, K)

    print(f"centroids:\n{centroids}")
    print(f"scratch inertia: {inertia:.3f}")

    # sklearn with k-means++ initialization and several restarts
    model = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42)
    model.fit(X)

    print(f"sklearn inertia: {model.inertia_:.3f}")

    # labels are only used for checking this synthetic example, not training
    # cluster numbers may be different so ordinary accuracy is not appropriate
    print(f"scratch adjusted Rand index: {adjusted_rand_score(y, labels):.3f}")
    print(f"sklearn adjusted Rand index: {adjusted_rand_score(y, model.labels_):.3f}")

    plt.figure()
    plt.scatter(X[:, 0], X[:, 1], c=labels)
    plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=140)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("K-means from scratch")

    """
    elbow method

    inertia usually decreases as K increases
    try to find a point after which the improvement becomes smaller
    """

    K_values = range(1, 9)
    errors = []

    for k in K_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        model.fit(X)
        errors.append(model.inertia_)

    plt.figure()
    plt.plot(K_values, errors, marker="o")
    plt.xlabel("K")
    plt.ylabel("inertia")
    plt.show()

# distance-based algorithm -> scaling matters if features use different units
# sensitive to outliers and non-spherical clusters
