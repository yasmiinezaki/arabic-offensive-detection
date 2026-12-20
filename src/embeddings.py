"""Step 6: build the vocabulary and the AraVec embedding matrix."""
from collections import Counter

import numpy as np
from gensim.models import Word2Vec

PAD, UNK = "<pad>", "<unk>"


def build_vocab(tweets, min_freq: int = 2) -> dict:
    counts = Counter()
    for tweet in tweets: 
        for word in tweet.split():
            counts[word] += 1
    vocab = {PAD: 0, UNK: 1}
    for word, count in counts.most_common():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def embedding_matrix(vocab: dict, aravec_path: str, dim: int = 300, seed: int = 1):
    """Returns (matrix, oov_rate). Unknown words get small random vectors."""
    w2vec = Word2Vec.load(aravec_path).wv
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.1, (len(vocab), dim)).astype("float32")
    #for padding only
    matrix[0] = 0.0
    missing = 0
    for word, idx in vocab.items():
        # skip for pad and unk
        if idx < 2:
            continue
        if word in w2vec:
            matrix[idx] = w2vec[word]
        else:
            missing += 1
    # return the embeddings and the ratio of the OOV words
    return matrix, missing / max(1, len(vocab) - 2)


def to_ids(tweet: str, vocab: dict) -> list:
    """Map each word to its id; unseen words become <unk>."""
    unk_id = vocab[UNK]
    ids = []
    for word in tweet.split():
        ids.append(vocab.get(word, unk_id))
    return ids


def pad(ids: list, vocab: dict, max_len: int) -> list:
    """Truncate to max_len, or pad with <pad> up to max_len."""
    ids = ids[:max_len]
    return ids + [vocab[PAD]] * (max_len - len(ids))


def encode(tweet: str, vocab: dict, max_len: int) -> list:
    return pad(to_ids(tweet, vocab), vocab, max_len)


