import re
from collections import Counter


"""
tokenization -> split text into tokens, then map tokens to integer ids

word-level: simple, but unknown words can be a problem
character-level: smaller vocabulary, longer sequences
subword-level: split frequent words and word fragments into tokens

token ids are just indices, their numerical values have no semantic meaning
"""


def word_tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text)


def char_tokenize(text):
    return list(text)


def build_vocab(tokens):
    vocab = ["<pad>", "<unk>"] + sorted(set(tokens))
    return {token: i for i, token in enumerate(vocab)}


def encode_words(text, vocab):
    return [vocab.get(token, vocab["<unk>"]) for token in word_tokenize(text)]


"""
byte pair encoding (BPE)

start with individual bytes (256 possible values)
count adjacent token pairs in the training corpus
merge the most common pair into a new token
repeat until the desired number of merges is reached

encode: apply the learned merges in the same order
decode: join the bytes represented by each token

byte-level BPE can encode text without an unknown token
this is a simplified version, no pre-tokenization or special-token rules
"""


def get_pairs(ids):
    return Counter(zip(ids, ids[1:]))


def merge_pair(ids, pair, new_id):
    result = []
    i = 0

    while i < len(ids):
        if i+1 < len(ids) and (ids[i], ids[i+1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1

    return result


def train_bpe(texts, num_merges):
    # UTF-8 bytes, not Unicode character ids
    sequences = [list(text.encode("utf-8")) for text in texts]

    vocab = {i: bytes([i]) for i in range(256)}
    merges = []

    for i in range(num_merges):
        counts = Counter()

        for ids in sequences:
            counts.update(get_pairs(ids))

        if not counts:
            break

        # deterministic tie breaking
        pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        new_id = 256 + i

        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        merges.append((pair, new_id))

        sequences = [merge_pair(ids, pair, new_id) for ids in sequences]

    return vocab, merges


def encode_bpe(text, merges):
    ids = list(text.encode("utf-8"))

    for pair, new_id in merges:
        ids = merge_pair(ids, pair, new_id)

    return ids


def decode_bpe(ids, vocab):
    raw = b"".join(vocab[i] for i in ids)
    return raw.decode("utf-8")


def pad_batch(sequences, pad_id):
    max_len = max(len(ids) for ids in sequences)

    padded = []
    masks = []

    for ids in sequences:
        n = max_len - len(ids)
        padded.append(ids + [pad_id]*n)
        masks.append([1]*len(ids) + [0]*n)

    return padded, masks


if __name__ == "__main__":
    text = "Machine learning is fun!"

    print(f"word tokens: {word_tokenize(text)}")
    print(f"character tokens: {char_tokenize(text)}")

    vocab = build_vocab(word_tokenize(text))
    print(f"word vocabulary: {vocab}")
    print(f"word ids: {encode_words(text, vocab)}")
    print(f"unknown word example: {encode_words('Machine models', vocab)}")


    # small corpus with repeated word fragments
    texts = [
        "learn learning learned",
        "machine learning",
        "deep learning",
        "reinforcement learning",
        "learnable embeddings"
    ]

    vocab, merges = train_bpe(texts, num_merges=25)

    print(f"BPE vocabulary size: {len(vocab)}")

    for pair, new_id in merges[:8]:
        print(f"merge {pair} -> {new_id}: {vocab[new_id]!r}")

    text = "machine learning!"

    ids = encode_bpe(text, merges)
    tokens = [vocab[i] for i in ids]

    print(f"original text: {text}")
    print(f"BPE tokens (bytes): {tokens}")
    print(f"token ids: {ids}")
    print(f"decoded: {decode_bpe(ids, vocab)}")
    print(f"original byte length: {len(text.encode('utf-8'))}")
    print(f"BPE length: {len(ids)}")


    # byte-level tokenization can represent unseen Unicode text
    text = "学习 AI"
    ids = encode_bpe(text, merges)
    print(f"unicode round trip: {decode_bpe(ids, vocab) == text}")

    # batching sequences of different lengths
    # pad id is separate from the learned byte vocabulary
    pad_id = len(vocab)

    sequences = [
        encode_bpe("learn", merges),
        encode_bpe("machine learning", merges)
    ]

    padded, attention_mask = pad_batch(sequences, pad_id)

    print(f"padded input ids: {padded}")
    print(f"attention mask: {attention_mask}")

    # padding mask: ignore padding positions
    # causal mask: prevent attention to future positions

    # WordPiece uses a different criterion to select merges
    # Unigram starts with a larger vocabulary and removes tokens
    # modern LLM tokenizers also define special tokens and chat formatting
