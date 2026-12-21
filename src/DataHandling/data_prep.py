"""Steps 2-3: convert raw datasets to data/processed/<name>_{train,val,test}.csv.

Output columns: tweet (cleaned), label (1 = offensive, 0 = not offensive), raw (original text,
used only by benchmark.py so that the timing includes the cleaning step).

Notes on splits:
  - The Hugging Face copies of OSACT 2020 / 2022 have only the official train and dev splits
    (no test labels). We use the official dev split as our TEST set and take 20% of train
    (stratified) as our VAL set for early stopping.
  - Test tweets that also appear in any dataset's train or val are removed, so every test set is
    unseen for every model (incl. the cross-dataset L-HSAB test).
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so src/ is on the path when run as a script
from DataHandling.preprocess import normalise
from datasets import load_dataset

OUT = Path("data/processed")
STATS = Path("results/tables/data_stats.csv")
LABEL_COLUMN = "label"
TWEET_COLUMN = "tweet"
RAW_COLUMN = "raw"
COLUMNS = [TWEET_COLUMN, LABEL_COLUMN, RAW_COLUMN]
VAL_SIZE = 0.2
SEED = 1


# Every loader returns {"train": df, "test": df} (or only "test") with columns tweet, label [0, 1]
def load_osact5() -> dict:
    ds = load_dataset("arbml/osact5_hatespeech")
    out = {}
    for hub_split, split in (("train", "train"), ("validation", "test")):  # official dev = our test
        df = ds[hub_split].to_pandas()
        feature = ds[hub_split].features["off"]
        if hasattr(feature, "int2str"):  # some splits store a class id, others the text itself
            df["off"] = df["off"].map(feature.int2str)  # class id -> "OFF" / "NOT_OFF"
        df[LABEL_COLUMN] = df["off"].map({"NOT_OFF": 0, "OFF": 1})
        assert df[LABEL_COLUMN].notna().all(), f"unexpected 'off' values: {df['off'].unique()}"
        out[split] = df[[TWEET_COLUMN, LABEL_COLUMN]]
    return out


def load_osact4() -> dict:
    ds = load_dataset("arbml/OSACT4_hatespeech")
    out = {}
    for hub_split, split in (("train", "train"), ("validation", "test")):  # official dev = our test
        df = ds[hub_split].to_pandas()
        df[LABEL_COLUMN] = df["offensive"]
        out[split] = df[[TWEET_COLUMN, LABEL_COLUMN]]
    return out


def load_lhsab() -> dict:
    """Unseen-data test set, so only a test split."""
    ds = load_dataset("arbml/L_HSAB")
    df = ds["train"].to_pandas()  # the only split on the hub
    # The hub copy is UTF-8 text that was wrongly decoded as latin-1; undo that.
    df[TWEET_COLUMN] = df["Tweet"].map(lambda t: t.encode("latin-1").decode("utf-8"))
    # 1 = abusive, 2 = hate, 3 = normal (0 is an unused null class)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].map({1: 1, 2: 1, 3: 0})
    df = df.dropna(subset=[LABEL_COLUMN])  # drop the unused 0 class (map turns it into NaN)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    return {"test": df[[TWEET_COLUMN, LABEL_COLUMN]]}


LOADERS = {"osact5": load_osact5, "osact4": load_osact4, "lhsab": load_lhsab}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[RAW_COLUMN] = df[TWEET_COLUMN].astype(str)
    df[TWEET_COLUMN] = df[RAW_COLUMN].map(normalise)
    df = df[df[TWEET_COLUMN] != ""]
    return df.drop_duplicates(subset=TWEET_COLUMN).reset_index(drop=True)


def split_train(splits: dict) -> dict:
    """Split train 80/20 into train/val, keeping the same offensive ratio in both."""
    if "train" not in splits:
        return splits
    train, val = train_test_split(splits["train"], test_size=VAL_SIZE,
                                  stratify=splits["train"][LABEL_COLUMN], random_state=SEED)
    return {**splits, "train": train, "val": val}


def drop_seen_test_tweets() -> None:
    """Remove from every <name>_test.csv the tweets found in any <name>_train/val.csv
    (same dataset or another one), so test sets stay unseen for every model."""
    seen = set()
    for path in list(OUT.glob("*_train.csv")) + list(OUT.glob("*_val.csv")):
        seen |= set(pd.read_csv(path)[TWEET_COLUMN].astype(str))
    for path in sorted(OUT.glob("*_test.csv")):
        test = pd.read_csv(path)
        in_seen = test[TWEET_COLUMN].astype(str).isin(seen)
        print(f"{path.stem}: dropped {in_seen.sum()} tweets also in a train/val set")
        test[~in_seen].to_csv(path, index=False)


def stats(name: str, split: str, df: pd.DataFrame) -> dict:
    n_total = len(df)
    n_offensive = int((df[LABEL_COLUMN] == 1).sum())
    return {
        "dataset": name, "split": split, "size": n_total,
        "offensive": n_offensive,
        "not_offensive": n_total - n_offensive,
        "offensive_%": round(100 * (n_offensive / n_total), 2),
        "avg_words": round(df[TWEET_COLUMN].astype(str).str.split().str.len().mean(), 2),
    }


def save_stats() -> None:
    """Rewrite the stats table from every processed file."""
    rows = []
    for path in sorted(OUT.glob("*_*.csv")):
        name, split = path.stem.rsplit("_", 1)
        rows.append(stats(name, split, pd.read_csv(path)))
    STATS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(STATS, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        splits = {key: clean(data) for key, data in LOADERS[name]().items()}
        for key, data in split_train(splits).items():  # key is train / val / test
            data[COLUMNS].to_csv(OUT / f"{name}_{key}.csv", index=False)
    drop_seen_test_tweets()
    save_stats()


if __name__ == "__main__":
    main()
