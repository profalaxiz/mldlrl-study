import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


"""
bag of words -> represent each document using word counts
TF-IDF -> give more weight to words that are important in a
document but not common across all documents

TF: term frequency, use raw word counts here
DF: number of documents containing a term

IDF = log((1 + N) / (1 + DF)) + 1

TF-IDF = TF * IDF

this is the smoothed IDF formula used by sklearn
L2 normalization makes document vectors have unit length
"""


def tokenize(text):
    # same token pattern as sklearn's default word analyzer
    # lowercase and keep tokens of at least 2 word characters
    return re.findall(r"\b\w\w+\b", text.lower())


def count_matrix(documents, vocab):
    X = np.zeros((len(documents), len(vocab)))

    for i, document in enumerate(documents):
        for word in tokenize(document):
            if word in vocab:
                X[i, vocab[word]] += 1

    return X


def l2_normalize(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)

    # empty documents or unknown-only queries have zero vectors
    return X / np.where(norms == 0, 1, norms)


def fit_tfidf(documents):
    words = sorted(set(word for doc in documents for word in tokenize(doc)))
    vocab = {word: i for i, word in enumerate(words)}

    X = count_matrix(documents, vocab)

    N = len(documents)
    df = (X > 0).sum(axis=0)
    idf = np.log((1 + N) / (1 + df)) + 1

    return vocab, idf


def transform_tfidf(documents, vocab, idf):
    X = count_matrix(documents, vocab)
    return l2_normalize(X*idf)


if __name__ == "__main__":
    documents = [
        "machine learning uses data",
        "deep learning uses neural networks",
        "reinforcement learning uses rewards",
        "the guitar produces audio signals"
    ]

    # fit vocabulary and IDF using the training documents only
    vocab, idf = fit_tfidf(documents)
    X = transform_tfidf(documents, vocab, idf)

    print(f"vocabulary: {vocab}")
    print(f"count matrix:\n{count_matrix(documents, vocab)}")
    print(f"TF-IDF shape: {X.shape}")

    print("IDF values:")
    for word in ["learning", "guitar", "rewards"]:
        print(f"{word}: {idf[vocab[word]]:.3f}")

    print(f"TF-IDF matrix:\n{np.round(X, 3)}")

    # sklearn version
    vectorizer = TfidfVectorizer()
    X_sk = vectorizer.fit_transform(documents)

    print(f"matrix matches sklearn: {np.allclose(X, X_sk.toarray())}")
    print(f"IDF matches sklearn: {np.allclose(idf, vectorizer.idf_)}")


    """
    document retrieval (simple search example)

    represent the query using the SAME vocabulary and IDF
    compare the query vector with each document

    cosine(a, b) = a @ b / (||a|| * ||b||)
    since vectors are already L2-normalized, just take the dot product
    """

    query = "neural networks for learning"

    q = transform_tfidf([query], vocab, idf)
    similarity = (X @ q.T).ravel()

    print(f"query: {query}")

    for i in np.argsort(similarity)[::-1]:
        print(f"{similarity[i]:.3f}: {documents[i]}")

    q_sk = vectorizer.transform([query])
    sk_similarity = cosine_similarity(X_sk, q_sk).ravel()

    print(f"similarity matches sklearn: {np.allclose(similarity, sk_similarity)}")

    # if every query word is unknown, the similarity scores are all 0
    print(f"unknown query vector: {transform_tfidf(['unseen vocabulary'], vocab, idf)}")


    # n-grams: include individual words and pairs of adjacent words
    bigram_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    bigram_X = bigram_vectorizer.fit_transform(documents)

    print(f"unigram feature count: {X.shape[1]}")
    print(f"unigram + bigram feature count: {bigram_X.shape[1]}")
    print(f"example features: {bigram_vectorizer.get_feature_names_out()[:10]}")

    # TF-IDF does not understand meaning or sentence structure
    # useful as a simple baseline for search and text classification
    # sklearn returns sparse matrices to save memory
    # fit_transform on training data, transform on validation/test data
