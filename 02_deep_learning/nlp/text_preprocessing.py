import re
import html
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


"""
text preprocessing

there is no single preprocessing pipeline for all NLP tasks

classical ML: often normalize case, tokenize, remove some punctuation
LLMs: usually keep punctuation, case, whitespace and special tokens
because these can carry useful information

choose preprocessing based on the task
"""


def normalize_unicode(text):
    # NFC combines equivalent character sequences
    # NFKC additionally changes some compatibility characters
    return unicodedata.normalize("NFC", text)


def clean_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def remove_html(text):
    # suitable for simple snippets, not a full HTML parser
    text = html.unescape(text)
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text):
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def tokenize(text):
    # keep simple contractions like "don't" as one token
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text)


def remove_punctuation(tokens):
    # keep words, numbers and contractions, discard standalone punctuation
    return [token for token in tokens if any(c.isalnum() for c in token)]


def remove_stopwords(tokens):
    # sklearn's English stopword list, keep common negation words
    stop_words = ENGLISH_STOP_WORDS - {"not", "no", "never", "nor", "neither", "cannot"}

    return [token for token in tokens if token.lower() not in stop_words]


def get_ngrams(tokens, n):
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def preprocess(text):
    # example pipeline for classical text classification
    text = normalize_unicode(text)
    text = remove_html(text)
    text = remove_urls(text)
    text = clean_whitespace(text.lower())

    tokens = tokenize(text)
    tokens = remove_punctuation(tokens)
    tokens = remove_stopwords(tokens)

    return tokens


if __name__ == "__main__":
    text = "<p>I don't like this model!</p>   It is not very accurate.\nVisit https://example.com"

    print(f"original: {text}")

    cleaned = normalize_unicode(text)
    cleaned = remove_html(cleaned)
    print(f"without HTML: {cleaned}")

    cleaned = remove_urls(cleaned)
    cleaned = clean_whitespace(cleaned.lower())
    print(f"normalized text: {cleaned}")

    tokens = tokenize(cleaned)
    print(f"tokens: {tokens}")

    tokens = remove_punctuation(tokens)
    print(f"without punctuation: {tokens}")

    tokens = remove_stopwords(tokens)
    print(f"without stopwords: {tokens}")

    # negation matters in sentiment classification
    print(f"negation example: {preprocess('This is not good!')}")


    # n-grams keep some information about local word order
    tokens = tokenize("machine learning is fun")

    print(f"unigrams: {get_ngrams(tokens, 1)}")
    print(f"bigrams: {get_ngrams(tokens, 2)}")
    print(f"trigrams: {get_ngrams(tokens, 3)}")


    """
    stemming vs lemmatization

    stemming: remove word endings using rules
        studies -> studi (example of Porter stemming)

    lemmatization: map a word to its dictionary form
        studies -> study
        better -> good (when used as a comparative adjective)

    both can lose information, usually not needed before an LLM tokenizer
    """


    # unicode normalization
    a = "café"
    b = "cafe\u0301"

    print(f"same raw string: {a == b}")
    print(f"same after normalization: {normalize_unicode(a) == normalize_unicode(b)}")

    # do not lowercase or remove punctuation blindly for LM training
    # e.g. "US" and "us" have different meanings
    # code, indentation and newline characters can be important

    prompt = "Explain causal attention:\n    Why mask future tokens?"

    print(f"LLM input (keep formatting): {prompt!r}")

    # for Maieutic-like dialogues, keep message roles and turn boundaries
    # format them using the model's chat template instead of flattening
    # preprocessing is different from tokenization and model training
