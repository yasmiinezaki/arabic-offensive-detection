"""Step 6: build the vocabulary and the AraVec embedding matrix."""
from collections import Counter

import numpy as np
from gensim.models import Word2Vec

PAD, UNK = "<pad>", "<unk>"
SPECIAL_TOKENS = [PAD, UNK]  # get ids 0 and 1


def load_aravec(path: str):
    """Load AraVec (a gensim Word2Vec .mdl file) and return its word vectors."""
    return Word2Vec.load(path).wv


def build_vocab(tweets, min_freq: int = 2, aravec=None, aravec_top_n: int = 0) -> dict:
    """Map words to ids. A word gets an id if
      - it is seen at least min_freq times in the training tweets, or
      - it is seen at least once and AraVec has a vector for it, or
      - it is one of the aravec_top_n most frequent AraVec words (so words that never
        appear in a small training set, or only in another dialect, are not all <unk>).
    """
    counts = Counter(word for tweet in tweets for word in tweet.split())
    words = [w for w, c in counts.most_common()
             if c >= min_freq or (aravec is not None and w in aravec)]
    if aravec is not None and aravec_top_n:
        seen = set(words)
        words += [w for w in aravec.index_to_key[:aravec_top_n] if w not in seen]
    return {word: idx for idx, word in enumerate(SPECIAL_TOKENS + words)}


def embedding_matrix(vocab: dict, aravec, dim: int = 300, seed: int = 1):
    """Returns (matrix, oov_rate). Words missing from AraVec keep a small random vector.
    oov_rate = share of vocabulary words (excluding <pad>/<unk>) that AraVec does not know."""
    matrix = np.random.default_rng(seed).normal(0, 0.1, (len(vocab), dim)).astype("float32")
    matrix[vocab[PAD]] = 0.0

    words = [word for word in vocab if word not in SPECIAL_TOKENS]
    known = [word for word in words if word in aravec]
    if known:
        matrix[[vocab[word] for word in known]] = np.stack([aravec[word] for word in known])
    return matrix, round(1 - len(known) / max(1, len(words)), 4)


def unk_rate(tweets, vocab: dict) -> float:
    """Share of word tokens in these tweets that become <unk>."""
    tokens = [word for tweet in tweets for word in tweet.split()]
    return round(sum(word not in vocab for word in tokens) / max(1, len(tokens)), 4)


def to_ids(tweet: str, vocab: dict, max_len: int) -> list:
    """Map each word to its id (unseen words become <unk>), truncated to max_len.
    An empty tweet becomes a single <unk>."""
    unk_id = vocab[UNK]
    ids = [vocab.get(word, unk_id) for word in tweet.split()][:max_len]
    return ids or [unk_id]


def pad(batch_ids: list, vocab: dict) -> list:
    """Pad every id list with <pad> up to the longest one in the batch."""
    width = max(len(ids) for ids in batch_ids)
    return [ids + [vocab[PAD]] * (width - len(ids)) for ids in batch_ids]


def encode(tweets: list, vocab: dict, max_len: int) -> list:
    """Turn a list of tweets into equal-length lists of ids."""
    return pad([to_ids(tweet, vocab, max_len) for tweet in tweets], vocab)
