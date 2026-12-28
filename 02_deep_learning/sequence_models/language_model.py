import numpy as np


"""
language modeling -> learn the probability of a sequence of tokens

autoregressive language model:
    P(x_1, ..., x_T) = product of P(x_t | x_1, ..., x_(t-1))

unigram: predict tokens without context
bigram: predict the next token using only the previous token

RNNs and transformers can use a longer context
"""


def encode(sentence, word_to_id):
    tokens = ["<bos>"] + sentence.split() + ["<eos>"]
    return np.array([word_to_id.get(word, word_to_id["<unk>"]) for word in tokens])


def get_pairs(sentences, word_to_id):
    X, Y = [], []

    for sentence in sentences:
        ids = encode(sentence, word_to_id)

        # shift by one position: input token -> next token target
        X.extend(ids[:-1])
        Y.extend(ids[1:])

    return np.array(X), np.array(Y)


def train_bigram(X, Y, V, alpha=0.1):
    # counts[i, j] = how many times token j appears after token i
    counts = np.zeros((V, V))
    np.add.at(counts, (X, Y), 1)

    # add smoothing to avoid zero probability for unseen combinations
    counts += alpha

    return counts / counts.sum(axis=1, keepdims=True)


def cross_entropy(probs, y):
    # negative log likelihood of the actual next token
    return -np.mean(np.log(probs[np.arange(len(y)), y]))


def perplexity(loss):
    # lower perplexity means better prediction on the evaluated tokens
    return np.exp(loss)


def sample_next(p, rng, temperature=1.0, top_k=None):
    if temperature < 0:
        raise ValueError("temperature must be nonnegative")

    # temperature = 0 -> greedy decoding
    if temperature == 0:
        return np.argmax(p)

    # dividing logits by temperature changes the probability distribution
    # lower temperature -> more focused, higher -> more random
    logits = np.full_like(p, -np.inf, dtype=float)
    allowed = p > 0
    logits[allowed] = np.log(p[allowed]) / temperature

    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be positive")

        indices = np.argsort(logits)[-top_k:]
        mask = np.ones(len(p), dtype=bool)
        mask[indices] = False
        logits[mask] = -np.inf

    p = np.exp(logits - np.max(logits))
    p /= p.sum()

    return rng.choice(len(p), p=p)


def generate(P, prompt, word_to_id, id_to_word, rng,
             max_new_tokens=10, temperature=1.0, top_k=None):
    ids = [word_to_id["<bos>"]]
    ids += [word_to_id.get(word, word_to_id["<unk>"]) for word in prompt.split()]

    for i in range(max_new_tokens):
        # use the last generated token as the next input
        p = P[ids[-1]].copy()

        # do not generate special input-only tokens in this example
        p[word_to_id["<bos>"]] = 0
        p[word_to_id["<unk>"]] = 0

        next_id = sample_next(p, rng, temperature, top_k)

        if next_id == word_to_id["<eos>"]:
            break

        ids.append(next_id)

    return " ".join(id_to_word[i] for i in ids[1:])


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # artificial corpus, not enough data to learn normal language
    train_sentences = [
        "the cat drinks milk",
        "the dog drinks water",
        "the bird eats seeds",
        "the cat eats food",
        "the dog eats food",
        "the bird drinks water"
    ]

    test_sentences = [
        "the cat drinks water",
        "the dog eats seeds",
        "the bird eats food"
    ]

    # build vocabulary using training data only
    vocab = ["<bos>", "<eos>", "<unk>"] + sorted(set(" ".join(train_sentences).split()))
    word_to_id = {word: i for i, word in enumerate(vocab)}
    id_to_word = {i: word for word, i in word_to_id.items()}
    V = len(vocab)

    ids = encode("the cat eats food", word_to_id)

    print(f"input tokens: {[id_to_word[i] for i in ids[:-1]]}")
    print(f"target tokens: {[id_to_word[i] for i in ids[1:]]}")

    X_train, Y_train = get_pairs(train_sentences, word_to_id)
    X_test, Y_test = get_pairs(test_sentences, word_to_id)

    P = train_bigram(X_train, Y_train, V)

    print(f"bigram probability matrix: {P.shape}")
    print(f"sum of probabilities in each row: {np.allclose(P.sum(axis=1), 1)}")

    p = P[word_to_id["drinks"]]

    print("next token after drinks:")
    for i in np.argsort(p)[-3:][::-1]:
        print(f"{id_to_word[i]}: {p[i]:.3f}")

    # unigram baseline: same distribution for every input
    counts = np.bincount(Y_train, minlength=V) + 0.1
    unigram = counts / counts.sum()

    unigram_loss = cross_entropy(np.tile(unigram, (len(Y_test), 1)), Y_test)
    train_loss = cross_entropy(P[X_train], Y_train)
    test_loss = cross_entropy(P[X_test], Y_test)

    print(f"unigram test perplexity: {perplexity(unigram_loss):.3f}")
    print(f"bigram train loss: {train_loss:.3f}")
    print(f"bigram test loss: {test_loss:.3f}")
    print(f"bigram test perplexity: {perplexity(test_loss):.3f}")

    """
    training vs generation

    training: predict the next token from the actual preceding tokens
    this is teacher forcing in a neural autoregressive model

    generation: append the predicted token and use it as context
    mistakes can affect subsequent predictions
    """

    for temperature in [0, 0.7, 1.5]:
        print(f"temperature {temperature}: {generate(P, 'the cat', word_to_id, id_to_word, rng, temperature=temperature, top_k=3)}")

    # bigrams cannot tell whether the subject was cat or bird
    # after the token "eats", the previous tokens no longer affect the output
    # transformers use causal self-attention to access earlier tokens
