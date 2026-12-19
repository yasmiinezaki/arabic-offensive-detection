"""Step 6: build the vocabulary and the AraVec embedding matrix."""
from collections import Counter

import numpy as np
from gensim.models import Word2Vec

PAD, UNK = "<pad>", "<unk>"


def build_vocab(texts, min_freq: int = 2) -> dict:
    counts = Counter(w for t in texts for w in t.split())
    vocab = {PAD: 0, UNK: 1}
    for word, c in counts.most_common():
        if c >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def embedding_matrix(vocab: dict, aravec_path: str, dim: int = 300, seed: int = 1):
    """Returns (matrix, oov_rate). Unknown words get small random vectors."""
    kv = Word2Vec.load(aravec_path).wv
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.1, (len(vocab), dim)).astype("float32")
    matrix[0] = 0.0
    missing = 0
    for word, idx in vocab.items():
        if idx < 2:
            continue
        if word in kv:
            matrix[idx] = kv[word]
        else:
            missing += 1
    return matrix, missing / max(1, len(vocab) - 2)


def encode(text: str, vocab: dict, max_len: int) -> list:
    ids = [vocab.get(w, 1) for w in text.split()][:max_len]
    return ids + [0] * (max_len - len(ids))
