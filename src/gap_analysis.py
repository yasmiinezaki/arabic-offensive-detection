"""Answer the main question: how does MARBERT's lead change under each spelling trick?

  gap    = macro-F1 of the big model - macro-F1 of the small model (averaged over training seeds)
  change = gap on disguised tweets - gap on clean tweets
           below 0: the lead shrinks | above 0: the lead grows | gap below 0: the lead is reversed

The 95% range comes from a paired bootstrap: draw the test tweets again with replacement, the same tweets
for both models, many times. If the range of `change` does not include 0, the change is clear.
It covers the choice of test tweets, not the choice of training seeds, so also report the std over seeds.

Example (after robustness.py):
  python src/gap_analysis.py --big marbert --small gru bilstm cnn_bilstm

Writes results/tables/gap.csv, or gap_<recipe>.csv for the fine-tuned models (--recipe finetuned or finetunedclean).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS = Path("results/predictions")


def load(model, dataset, train_dataset, train_size, recipe):
    """All prediction files of one model: a list with one table per training seed."""
    files = sorted(PREDICTIONS.glob(f"{recipe}_{train_dataset}_{model}_{train_size}_seed*__{dataset}.csv"))
    if not files:
        raise SystemExit(f"No predictions for {model} on {dataset}: run src/robustness.py first")
    return [pd.read_csv(f) for f in files]


def macro_f1(labels, pred, draws):
    """Macro-F1 for every row of draws (each row = the tweet numbers of one bootstrap sample)."""
    code = (2 * labels + pred)[draws]  # 0 = TN, 1 = FP, 2 = FN, 3 = TP
    tn, fp, fn, tp = ((code == k).sum(axis=1) for k in range(4))
    f1_off = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_not = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    return (f1_off + f1_not) / 2


def mean_f1(tables, column, draws):
    return np.mean([macro_f1(t["label"].to_numpy(), t[column].to_numpy(), draws) for t in tables], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", default="marbert")
    ap.add_argument("--small", nargs="+", default=["gru", "bilstm", "cnn_bilstm"])
    ap.add_argument("--datasets", nargs="+", default=["osact4", "osact5", "lhsab"])
    ap.add_argument("--train_dataset", default="osact5")
    ap.add_argument("--train_size", default="full")
    ap.add_argument("--recipe", default="shared", help="only runs trained with this recipe")
    ap.add_argument("--rounds", type=int, default=1000)
    args = ap.parse_args()

    rows = []
    for dataset in args.datasets:
        big = load(args.big, dataset, args.train_dataset, args.train_size, args.recipe)
        n = len(big[0])
        # row 0 = the real test set, the other rows = bootstrap samples
        draws = np.vstack([np.arange(n), np.random.default_rng(1).integers(0, n, (args.rounds, n))])
        columns = [c for c in big[0].columns if c != "label"]
        big_f1 = {c: mean_f1(big, c, draws) for c in columns}
        for name in args.small:
            small = load(name, dataset, args.train_dataset, args.train_size, args.recipe)
            assert all(t["label"].equals(big[0]["label"]) for t in big + small), "different test tweets"
            small_f1 = {c: mean_f1(small, c, draws) for c in columns}
            clean_gap = big_f1["clean_0.0"] - small_f1["clean_0.0"]
            for c in columns:
                trick, share = c.rsplit("_", 1)
                gap = big_f1[c] - small_f1[c]
                change = gap - clean_gap
                low, high = np.percentile(change[1:], [2.5, 97.5])
                gap_low, gap_high = np.percentile(gap[1:], [2.5, 97.5])
                rows.append({"test_set": dataset, "small_model": name, "trick": trick, "share": float(share),
                             "big_f1": big_f1[c][0], "small_f1": small_f1[c][0],
                             "gap": gap[0], "gap_low": gap_low, "gap_high": gap_high,
                             "change": change[0], "change_low": low, "change_high": high,
                             "clear": bool(low > 0 or high < 0), "seeds_big": len(big), "seeds_small": len(small)})
    table = pd.DataFrame(rows).round(4)
    out = Path("results/tables/gap.csv" if args.recipe == "shared" else f"results/tables/gap_{args.recipe}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table[["test_set", "small_model", "trick", "share", "gap", "change", "change_low", "change_high",
                 "clear"]].to_string(index=False))


if __name__ == "__main__":
    main()
