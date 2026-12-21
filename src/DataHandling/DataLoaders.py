"""Load the processed CSVs written by data_prep.py and make the low-data samples."""
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_PATH = "data/processed"


def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["tweet"] = df["tweet"].fillna("").astype(str)
    return df


def load_splits(dataset_name: str, extra_test=()) -> dict:
    """Read <dataset>_{train,val,test}.csv, plus <name>_test.csv for every extra_test dataset."""
    splits = {split: _read(f"{PROCESSED_PATH}/{dataset_name}_{split}.csv")
              for split in ("train", "val", "test")}
    for name in extra_test or []:
        splits[name] = _read(f"{PROCESSED_PATH}/{name}_test.csv")
    return splits


def sample(df: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """A stratified sample of `size` tweets (same offensive share); the whole df if it is smaller."""
    if size >= len(df):
        return df
    part, _ = train_test_split(df, train_size=size, stratify=df["label"], random_state=seed)
    return part


def limit_data(splits: dict, train_size, val_size, seed: int) -> dict:
    """Low-data runs: shrink train (and val) to the labelled-tweet budget.

    train_size: "full" or a number of tweets.
    val_size:   "full", a number, or "auto". "auto" keeps the full val set for full-data runs and
                uses train_size / 4 for low-data runs (the same 80/20 ratio as the full data), so
                a "500 tweets" run really uses 500 + 125 labelled tweets, not 500 + ~1,700.
    """
    splits = dict(splits)
    if str(train_size) != "full":
        splits["train"] = sample(splits["train"], int(train_size), seed)
    if str(val_size) == "auto":
        val_size = "full" if str(train_size) == "full" else max(1, round(int(train_size) / 4))
    if str(val_size) != "full":
        splits["val"] = sample(splits["val"], int(val_size), seed)
    return splits
