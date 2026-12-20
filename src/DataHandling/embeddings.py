"""Step 6: build the vocabulary and the AraVec embedding matrix."""
import json
from collections import Counter
from pathlib import Path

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


