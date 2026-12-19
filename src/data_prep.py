"""Steps 2-3: convert raw datasets to data/processed/<name>_{train,dev,test}.csv.

Output columns: id, text, label (1 = offensive, 0 = not offensive).
"""
import argparse
from pathlib import Path

import pandas as pd

from preprocess import normalise

RAW = Path("data/raw")
OUT = Path("data/processed")


def load_osact2022() -> dict:
    # TODO: read the official train/dev/test files from data/raw/osact2022/
    # and map OFF -> 1, NOT_OFF -> 0.
    raise NotImplementedError


def load_osact2020() -> dict:
    # TODO: same as above for data/raw/osact2020/
    raise NotImplementedError


def load_lhsab() -> dict:
    # TODO: data/raw/lhsab/. Map abusive + hate -> 1, normal -> 0. Test split only.
    raise NotImplementedError


LOADERS = {"osact2022": load_osact2022, "osact2020": load_osact2020, "lhsab": load_lhsab}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].astype(str).map(normalise)
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def stats(name: str, split: str, df: pd.DataFrame) -> dict:
    return {
        "dataset": name, "split": split, "size": len(df),
        "offensive_pct": round(100 * df["label"].mean(), 1),
        "avg_words": round(df["text"].str.split().str.len().mean(), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.datasets:
        for split, df in LOADERS[name]().items():
            df = clean(df)
            df[["id", "text", "label"]].to_csv(OUT / f"{name}_{split}.csv", index=False)
            rows.append(stats(name, split, df))
    # TODO: check OSACT 2020 vs 2022 overlap and drop shared tweets from test sets.
    pd.DataFrame(rows).to_csv("results/tables/data_stats.csv", index=False)


if __name__ == "__main__":
    main()
