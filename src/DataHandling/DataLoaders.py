import os

import pandas as pd

# Which preprocessing the data was built with. Unset = the team's original data (data/processed).
# PREPROCESSING=newprep = the new cleaning (data/processed_newprep); run names then start with "newprep-".
PREPROCESSING = os.environ.get("PREPROCESSING", "")
PROCESSED_PATH = f"data/processed_{PREPROCESSING}" if PREPROCESSING else "data/processed"


def recipe_name(recipe: str) -> str:
    """The recipe as it appears in run names: e.g. shared -> newprep-shared with the new preprocessing."""
    return f"{PREPROCESSING}-{recipe}" if PREPROCESSING else recipe


def check_preprocessing(cfg: dict, what: str) -> None:
    """Stop if a checkpoint was trained with another preprocessing than the one selected now."""
    trained = str(cfg.get("recipe", "")).split("-")[0] if "-" in str(cfg.get("recipe", "")) else ""
    if trained != PREPROCESSING:
        raise SystemExit(f"STOP: {what} was trained with preprocessing '{trained or 'original'}', but "
                         f"PREPROCESSING is '{PREPROCESSING or 'original'}'. Set the same one.")


# read one processed csv; empty tweets come back as "" instead of NaN
def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["tweet"] = df["tweet"].fillna("").astype(str)
    return df

# loads train/val/test splits for a dataset (ex: OSACT2022)
# we have an optional list of extra test datasets to include (ex: test of OSACT2020)
def load_splits(dataset_name: str, extra_test=()) -> dict:
    splits = {}
    for split in ("train", "val", "test"):
        splits[split] = _read(f"{PROCESSED_PATH}/{dataset_name}_{split}.csv")

    for name in extra_test or []:
        splits[name] = _read(f"{PROCESSED_PATH}/{name}_test.csv")
        
    return splits
