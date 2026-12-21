"""Steps 2-3: convert raw datasets to data/processed/<name>_{train,val,test}.csv.

Output columns: id, tweet, label (1 = offensive, 0 = not offensive).
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so src/ is on the path when run as a script
from DataHandling.preprocess import normalise
from datasets import load_dataset

RAW = Path("data/raw")
OUT = Path("data/processed")
STATS = Path("results/tables/data_stats.csv")
LABEL_COLUMN = "label"
TWEET_COLUMN = "tweet"
VAL_SIZE = 0.2
SEED = 1
# the output data will be as follows : 
#out[train] = id [1:inf], tweet [arabic tweet], label [0,1] 
#out[test] = id [1:inf], tweet [arabic tweet], label [0,1] 
def load_osact5() -> dict:
    ds = load_dataset("arbml/osact5_hatespeech")
    out = {}
    
    df = ds["train"].to_pandas()
    df["off"] = df["off"].map(ds["train"].features["off"].int2str)  # class id -> "OFF" / "NOT_OFF"
    df[LABEL_COLUMN] = df["off"].map({"NOT_OFF": 0, "OFF": 1})
    out["train"] = df[[TWEET_COLUMN, LABEL_COLUMN]]

    df = ds["validation"].to_pandas()
    df["off"] = df["off"].map(ds["validation"].features["off"].int2str)  # class id -> "OFF" / "NOT_OFF"
    df[LABEL_COLUMN] = df["off"].map({"NOT_OFF": 0, "OFF": 1})
    out["test"] = df[[TWEET_COLUMN, LABEL_COLUMN]]
    return out

# the output data will be as follows : 
#out[train] = id [1:inf], tweet [arabic tweet], label [0,1] 
#out[test] = id [1:inf], tweet [arabic tweet], label [0,1]
def load_osact4() -> dict:
    ds = load_dataset("arbml/OSACT4_hatespeech")
    out = {}
    
    df = ds["train"].to_pandas()

    df[LABEL_COLUMN] = df["offensive"]
    out["train"] = df[[TWEET_COLUMN, LABEL_COLUMN]]

    df = ds["validation"].to_pandas()
    df[LABEL_COLUMN] = df["offensive"]
    out["test"] = df[[TWEET_COLUMN, LABEL_COLUMN]]
    return out


# the output data will be as follows :
# out[test] = tweet [arabic tweet], label [0,1] (unseen-data test set, so no train split)
# we will use it as a test dataset
def load_lhsab() -> dict:
    ds = load_dataset("arbml/L_HSAB")
    df = ds["train"].to_pandas()  # the only split on the hub
    # The hub copy is UTF-8 text that was wrongly decoded as latin-1; undo that.
    df[TWEET_COLUMN] = df["Tweet"].map(lambda t: t.encode("latin-1").decode("utf-8"))
    # 1 = abusive, 2 = hate, 3 = normal (0 is an unused null class)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].map({1: 1, 2: 1, 3: 0})
    df = df.dropna(subset=[LABEL_COLUMN])  # drop the unused 0 class (map turns it into NaN)

    return {"test": df[[TWEET_COLUMN, LABEL_COLUMN]]}

LOADERS = {"osact5": load_osact5, "osact4": load_osact4, "lhsab": load_lhsab}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TWEET_COLUMN] = df[TWEET_COLUMN].astype(str).map(normalise)
    return df.drop_duplicates(subset=TWEET_COLUMN).reset_index(drop=True)


def drop_train_overlap(splits: dict, name: str) -> dict:
    """Remove test tweets that also appear in train, so the test set stays unseen."""
    if "train" not in splits or "test" not in splits:
        return splits
    test = splits["test"]
    in_train = test[TWEET_COLUMN].isin(splits["train"][TWEET_COLUMN])
    print(f"{name}: dropped {in_train.sum()} test tweets also in train")
    return {**splits, "test": test[~in_train].reset_index(drop=True)}


def split_train(splits: dict) -> dict:
    """Split train 80/20 into train/val, keeping the same offensive ratio in both."""
    if "train" not in splits:
        return splits
    train, val = train_test_split(splits["train"], test_size=VAL_SIZE,
                                  stratify=splits["train"][LABEL_COLUMN], random_state=SEED)
    return {**splits, "train": train, "val": val}


def stats(name: str, split: str, df: pd.DataFrame) -> dict:
    n_total = len(df)
    n_offensive = int((df[LABEL_COLUMN] == 1).sum())
    return {
        "dataset": name, "split": split, "size": n_total,
        "offensive": n_offensive,
        "not_offensive": n_total - n_offensive,
        "offensive_%": round(100 * (n_offensive / n_total), 2),
        "avg_words": round(df[TWEET_COLUMN].str.split().str.len().mean(), 2),
    }


def save_stats(rows: list) -> None:
    """Add rows to the stats table; a re-run replaces that dataset/split's old row."""
    df = pd.DataFrame(rows)
    if STATS.exists():
        df = pd.concat([pd.read_csv(STATS), df], ignore_index=True)
        df = df.drop_duplicates(subset=["dataset", "split"], keep="last")
    df.to_csv(STATS, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.datasets:
        splits = {}
        for key, data in LOADERS[name]().items():
            splits[key] = clean(data)
        splits = drop_train_overlap(splits, name)
        # key will be train/val/test
        for key, data in split_train(splits).items():
            data[[TWEET_COLUMN, LABEL_COLUMN]].to_csv(OUT / f"{name}_{key}.csv", index=False)
            rows.append(stats(name, key, data))
    # TODO: check OSACT 4 vs 5 overlap and drop shared tweets from test sets.
    save_stats(rows)


if __name__ == "__main__":
    main()
