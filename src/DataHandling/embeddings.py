"""Step 6: build the vocabulary and the AraVec embedding matrix."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

PAD, UNK = "<pad>", "<unk>"
SPECIAL_TOKENS = [PAD, UNK]  # get ids 0 and 1


def build_vocab(tweets, min_freq: int = 2) -> dict:
    """Map every word seen at least min_freq times to an id."""
    counts = Counter(word for tweet in tweets for word in tweet.split())
    frequent = [word for word, count in counts.most_common() if count >= min_freq]
    return {word: idx for idx, word in enumerate(SPECIAL_TOKENS + frequent)}


def embedding_matrix(vocab: dict, aravec_path: str, dim: int = 300, seed: int = 1):
    """Returns (matrix, oov_rate). Words missing from AraVec keep a small random vector."""
    aravec = Word2Vec.load(aravec_path).wv
    matrix = np.random.default_rng(seed).normal(0, 0.1, (len(vocab), dim)).astype("float32")
    matrix[vocab[PAD]] = 0.0

    words = [word for word in vocab if word not in SPECIAL_TOKENS]
    known = [word for word in words if word in aravec]
    matrix[[vocab[word] for word in known]] = [aravec[word] for word in known]
    return matrix, 1 - len(known) / max(1, len(words))


def save_embeddings(vocab: dict, embedding, oov_rate: float, out_dir: str) -> None:
    """Save vocab.json and matrix.npy so AraVec only has to be loaded once."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({"oov_rate": oov_rate, "vocab": vocab}, f, ensure_ascii=False)
    np.save(out / "embedding.npy", embedding)


def load_embeddings(out_dir: str):
    """Returns (vocab, matrix, oov_rate) saved by save_embeddings."""
    out = Path(out_dir)
    with open(out / "vocab.json", encoding="utf-8") as f:
        saved = json.load(f)
    return saved["vocab"], np.load(out / "embedding.npy"), saved["oov_rate"]


def get_embeddings(tweets, aravec_path: str, out_dir: str, dim: int = 300):
    """Load the saved vocab/matrix if present, otherwise build and save them."""
    if (Path(out_dir) / "embedding.npy").exists():
        return load_embeddings(out_dir)
    vocab = build_vocab(tweets)
    embedding, oov_rate = embedding_matrix(vocab, aravec_path, dim)
    save_embeddings(vocab, embedding, oov_rate, out_dir)
    return vocab, embedding, oov_rate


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


