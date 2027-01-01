import numpy as np
from collections import Counter


"""
Word2Vec -> learn word embeddings from nearby words

skip-gram: given a center word, predict context words
CBOW: given context words, predict the center word

two embedding matrices:
    E: input embeddings (V, D)
    U: output embeddings (V, D)

Word2Vec often uses negative sampling instead of calculating
softmax probabilities over the entire vocabulary
"""


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def softmax(Z):
    E = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)


def get_skipgram_pairs(sentences, vocab, window_size=2):
    pairs = []

    for sentence in sentences:
        ids = [vocab[word] for word in sentence.split()]

        for i, center in enumerate(ids):
            for j in range(max(0, i-window_size), min(len(ids), i+window_size+1)):
                if i != j:
                    pairs.append((center, ids[j]))

    return np.array(pairs)


"""
skip-gram with negative sampling (SGNS)

positive pair: actual center/context pair
negative pairs: randomly sampled words that act as contrast

loss = -log(sigmoid(v_center @ u_positive))
       -sum(log(sigmoid(-v_center @ u_negative)))

usually sample negatives using word_count**0.75
the output scores are independent binary scores, not a softmax distribution
"""


def train_skipgram(pairs, counts, D=8, n_negative=4,
                   learning_rate=0.03, epochs=100, seed=42):
    rng = np.random.default_rng(seed)

    V = len(counts)
    E = rng.normal(0, 0.1, size=(V, D))
    U = rng.normal(0, 0.1, size=(V, D))

    sampling_probs = counts.astype(float)**0.75
    sampling_probs /= sampling_probs.sum()

    for epoch in range(epochs):
        total_loss = 0

        for i in rng.permutation(len(pairs)):
            center, positive = pairs[i]

            # exclude the actual context word from negative samples
            probs = sampling_probs.copy()
            probs[positive] = 0
            probs /= probs.sum()

            negatives = rng.choice(V, size=n_negative, p=probs)
            targets = np.concatenate(([positive], negatives))
            y = np.array([1] + [0]*n_negative)

            # copy before updating either embedding matrix
            v = E[center].copy()
            u = U[targets].copy()

            z = u @ v

            # numerically stable binary cross entropy, sum per training pair
            total_loss += np.sum(np.logaddexp(0, np.where(y == 1, -z, z)))

            dz = sigmoid(z) - y

            d_v = dz @ u
            d_u = dz[:, None]*v[None, :]

            E[center] -= learning_rate*d_v

            # a negative word can be sampled multiple times
            np.add.at(U, targets, -learning_rate*d_u)

        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"skip-gram epoch {epoch}, loss = {total_loss/len(pairs):.4f}")

    return E, U


"""
CBOW

average the embeddings of nearby words
use the average vector to predict the center word

use full softmax here to keep the implementation simple
each example has one word on the left and one on the right
"""


def get_cbow_data(sentences, vocab):
    X, y = [], []

    for sentence in sentences:
        ids = [vocab[word] for word in sentence.split()]

        for i in range(1, len(ids)-1):
            X.append([ids[i-1], ids[i+1]])
            y.append(ids[i])

    return np.array(X), np.array(y)


def train_cbow(X, y, V, D=8, learning_rate=0.3, epochs=600, seed=42):
    rng = np.random.default_rng(seed)

    E = rng.normal(0, 0.1, size=(V, D))
    W = rng.normal(0, 0.1, size=(D, V))
    b = np.zeros(V)

    m = len(X)
    context_size = X.shape[1]

    for epoch in range(epochs):
        A = E[X].mean(axis=1)    # (m, D)
        Z = A @ W + b
        P = softmax(Z)

        shifted = Z - Z.max(axis=1, keepdims=True)
        loss = np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(m), y])

        dZ = P.copy()
        dZ[np.arange(m), y] -= 1
        dZ /= m

        dW = A.T @ dZ
        db = dZ.sum(axis=0)
        dA = dZ @ W.T

        dE = np.zeros_like(E)

        # distribute the average's gradient to all context words
        for j in range(context_size):
            np.add.at(dE, X[:, j], dA / context_size)

        E -= learning_rate*dE
        W -= learning_rate*dW
        b -= learning_rate*db

        if epoch % 200 == 0 or epoch == epochs - 1:
            print(f"CBOW epoch {epoch}, loss = {loss:.4f}")

    return E, W, b


def most_similar(word, E, vocab, id_to_word, k=3):
    idx = vocab[word]

    # cosine similarity
    E_norm = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    similarities = E_norm @ E_norm[idx]
    similarities[idx] = -np.inf

    return [(id_to_word[i], similarities[i]) for i in np.argsort(similarities)[-k:][::-1]]


if __name__ == "__main__":
    sentences = [
        "the cat drinks milk",
        "the dog drinks milk",
        "the cat eats food",
        "the dog eats food",
        "the bird eats seeds",
        "the bird drinks water",
        "the fish swims in water",
        "the bird flies in air"
    ]

    word_counts = Counter(" ".join(sentences).split())
    words = sorted(word_counts)

    vocab = {word: i for i, word in enumerate(words)}
    id_to_word = {i: word for word, i in vocab.items()}
    counts = np.array([word_counts[word] for word in words])

    pairs = get_skipgram_pairs(sentences, vocab, window_size=1)

    print(f"vocabulary size: {len(vocab)}")
    print(f"skip-gram pairs: {len(pairs)}")

    E, U = train_skipgram(pairs, counts)

    print(f"input embedding shape: {E.shape}")
    print(f"words similar to cat: {most_similar('cat', E, vocab, id_to_word)}")

    X, y = get_cbow_data(sentences, vocab)

    E, W, b = train_cbow(X, y, len(vocab))

    context = [vocab["cat"], vocab["milk"]]
    p = softmax(E[context].mean(axis=0) @ W + b)

    print(f"CBOW prediction for cat ... milk: {id_to_word[np.argmax(p)]}")

    # only a tiny corpus, similarity values are not reliable semantic results
    # Word2Vec embeddings are static, one vector per word
    # transformer hidden representations depend on the surrounding context
