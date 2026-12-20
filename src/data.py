"""Load the processed CSVs (made by data_prep.py) and build the train / dev / test splits.

Every model gets exactly the same splits for the same dataset, train_size and seed.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED = Path("data/processed")
TEXT, LABEL = "tweet", "label"


def read(dataset: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / f"{dataset}_{split}.csv")
    df = df.dropna(subset=[TEXT, LABEL])
    df[LABEL] = df[LABEL].astype(int)
    return df.reset_index(drop=True)


def load_splits(cfg: dict) -> dict:
    """Returns {"train": df, "dev": df, "test": df, "<extra>": df, ...}."""
    full_train = read(cfg["dataset"], "train")

    # The dev set is fixed (seed 0) so it never changes between runs or models.
    train, dev = train_test_split(full_train, test_size=cfg["dev_ratio"],
                                  stratify=full_train[LABEL], random_state=0)

    # Low-data runs: a stratified sample of the training part, different per seed.
    size = cfg["train_size"]
    if size != "full" and int(size) < len(train):
        train, _ = train_test_split(train, train_size=int(size),
                                    stratify=train[LABEL], random_state=cfg["seed"])

    splits = {"train": train.reset_index(drop=True), "dev": dev.reset_index(drop=True),
              "test": read(cfg["dataset"], "test")}
    for name in cfg.get("extra_test") or []:
        if (PROCESSED / f"{name}_test.csv").exists():
            splits[name] = read(name, "test")
    return splits
