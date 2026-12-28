import numpy as np


"""
one-hot encoding vs embeddings

vocabulary size = V
embedding dimension = D

one-hot vector: V values, one 1 and the rest 0
embedding: D continuous values, usually D is much smaller than V

embedding matrix E: (V, D)
each row corresponds to one token in the vocabulary
"""


def one_hot(ids, V):
    return np.eye(V)[ids]


def cosine_similarity(a, b):
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return np.dot(a, b) / max(norm, 1e-12)


def softmax(Z):
    e = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # simple word-level tokenization, not a real subword tokenizer
    sentences = [
        "cat drinks milk",
        "dog drinks milk",
        "cat eats food",
        "dog eats food",
        "bird eats seeds",
        "bird drinks water"
    ]

    vocab = ["<unk>"] + sorted(set(" ".join(sentences).split()))
    word_to_id = {word: i for i, word in enumerate(vocab)}
    id_to_word = {i: word for word, i in word_to_id.items()}

    V = len(vocab)
    D = 4

    tokens = "cat drinks milk".split()
    ids = np.array([word_to_id.get(word, 0) for word in tokens])

    print(f"vocabulary: {word_to_id}")
    print(f"token ids: {ids}")

    E = rng.normal(0, 0.1, size=(V, D))
    X = one_hot(ids, V)

    # multiplying a one-hot vector by E selects one row
    A = X @ E
    B = E[ids]    # lookup is more efficient than one-hot multiplication

    print(f"one-hot shape: {X.shape}")
    print(f"embedding matrix shape: {E.shape}")
    print(f"token embeddings:\n{B}")
    print(f"same output: {np.allclose(A, B)}")

    # a batch of sequences of equal length
    batch_ids = np.array([
        [word_to_id[w] for w in "cat drinks milk".split()],
        [word_to_id[w] for w in "dog eats food".split()]
    ])

    print(f"batch token ids: {batch_ids.shape}")
    print(f"batch embeddings: {E[batch_ids].shape}")    # (N, T, D)


    """
    learning embeddings from context (small skip-gram example)

    given a center word, predict a nearby word in the sentence
    E contains the input embeddings, W contains the output weights

    logits = E[center_ids] @ W
    cross entropy loss updates both E and W

    random embeddings do not contain learned semantic information
    """

    centers = []
    contexts = []
    window_size = 1

    for sentence in sentences:
        tokens = sentence.split()

        for i, word in enumerate(tokens):
            for j in range(max(0, i-window_size), min(len(tokens), i+window_size+1)):
                if i != j:
                    centers.append(word_to_id[word])
                    contexts.append(word_to_id[tokens[j]])

    centers = np.array(centers)
    contexts = np.array(contexts)

    W = rng.normal(0, 0.1, size=(D, V))
    b = np.zeros(V)
    m = len(centers)

    print(f"training pairs: {m}")

    learning_rate = 0.3

    for epoch in range(500):
        A = E[centers]
        Z = A @ W + b
        P = softmax(Z)

        # cross entropy directly from logits
        Z_shift = Z - Z.max(axis=1, keepdims=True)
        loss = np.mean(np.log(np.exp(Z_shift).sum(axis=1)) - Z_shift[np.arange(m), contexts])

        dZ = P.copy()
        dZ[np.arange(m), contexts] -= 1
        dZ /= m

        dW = A.T @ dZ
        db = dZ.sum(axis=0)
        dA = dZ @ W.T

        dE = np.zeros_like(E)

        # the same token may appear multiple times in a batch
        # np.add.at accumulates all the gradients for that row
        np.add.at(dE, centers, dA)

        E -= learning_rate*dE
        W -= learning_rate*dW
        b -= learning_rate*db

        if epoch % 100 == 0 or epoch == 499:
            print(f"epoch {epoch}, loss = {loss:.4f}")

    word = "cat"
    p = softmax(E[word_to_id[word]] @ W + b)

    print(f"context predictions for {word}:")
    for i in np.argsort(p)[-3:][::-1]:
        print(f"{id_to_word[i]}: {p[i]:.3f}")

    cat = E[word_to_id["cat"]]
    dog = E[word_to_id["dog"]]
    print(f"cat/dog cosine similarity: {cosine_similarity(cat, dog):.3f}")

    # only a toy corpus, not enough data to learn general word semantics
    # in transformers, the embedding matrix is learned with the model
    # the same token starts with the same embedding, attention adds context
