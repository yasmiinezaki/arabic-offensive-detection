"""Step 5: stratified low-data training subsets (same class balance as full set)."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="osact2022")
    ap.add_argument("--sizes", nargs="+", type=int, default=[500, 1000])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    train = pd.read_csv(f"data/processed/{args.dataset}_train.csv")
    out = Path("data/subsets")
    out.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        for seed in args.seeds:
            sub, _ = train_test_split(train, train_size=size, stratify=train["label"],
                                      random_state=seed)
            sub[["id"]].to_csv(out / f"{args.dataset}_{size}_seed{seed}.csv", index=False)


if __name__ == "__main__":
    main()
