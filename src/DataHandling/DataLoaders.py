"""Load the processed CSVs and turn them into embeddings and DataLoaders for the RNN models."""
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from DataHandling.TweetsDataset import TweetDataset
from DataHandling.embeddings import embedding_matrix, load_embeddings, save_embeddings

PROCESSED_PATH = "data/processed"
CACHE = "embeddings/cache"
EMBEDDING_DIM = 300
EMBEDDING_PATH = "embeddings/aravec_twitter_cbow_300.mdl"


def load_splits(dataset_name: str) -> dict:
    """Read <dataset>_{train,val,test}.csv into a dict of DataFrames."""
    splits = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(f"{PROCESSED_PATH}/{dataset_name}_{split}.csv")
        df["tweet"] = df["tweet"].astype(str)
        splits[split] = df
    return splits


def get_embedding(vocab: dict, dataset_name: str):
    """Returns (embedding, oov_rate). Uses the saved copy if it was built from the same vocab."""
    cache_dir = f"{CACHE}/{dataset_name}"
    if (Path(cache_dir) / "embedding.npy").exists():
        saved_vocab, embedding, oov_rate = load_embeddings(cache_dir)
        if saved_vocab == vocab:
            return embedding, oov_rate
    embedding, oov_rate = embedding_matrix(vocab, EMBEDDING_PATH, EMBEDDING_DIM)
    save_embeddings(vocab, embedding, oov_rate, cache_dir)
    return embedding, oov_rate


def get_loaders(splits: dict, vocab: dict, max_len: int, batch_size: int) -> dict:
    """Returns train/val/test DataLoaders; only train is shuffled."""
    loaders = {}
    for split, df in splits.items():
        loaders[split] = DataLoader(TweetDataset(df, vocab, max_len),
                                    batch_size=batch_size, shuffle=(split == "train"))
    return loaders
