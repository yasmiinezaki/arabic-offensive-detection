import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import PREDICTIONS


# All prediction files of one model (trained on all of OSACT 2022) on one test set: one table per training seed
def load(model, dataset, recipe):
    files = sorted(PREDICTIONS.glob(f"{recipe}_osact5_{model}_full_seed*__{dataset}.csv"))
    # robustness.py writes these files, so it must run first
    if not files:
        raise SystemExit(f"No predictions for {model} on {dataset}: run src/robustness.py first")
    tables = []
    for f in files:
        tables.append(pd.read_csv(f))
    return tables


# Paired bootstrap: row 0 = the real test set (every tweet once), the other rows = test tweets drawn again with
# replacement. The same draws are used for every model, so the models are compared on the same tweets.
def bootstrap_draws(n, rounds):
    samples = np.random.default_rng(1).integers(0, n, (rounds, n))
    return np.vstack([np.arange(n), samples])


# 95% range of a value over the bootstrap samples (row 0, the real test set, is left out)
def interval(values):
    return np.percentile(values[1:], [2.5, 97.5])


# Macro-F1 for every row of draws, computed from the counts of each (label, prediction) pair
def macro_f1(labels, pred, draws):
    code = (2 * labels + pred)[draws]  # 0 = TN, 1 = FP, 2 = FN, 3 = TP
    # how many times each code appears in every row
    counts = []
    for k in range(4):
        counts.append((code == k).sum(axis=1))
    tn, fp, fn, tp = counts
    # F1 of each class; np.maximum avoids a division by 0 when a class is never there
    f1_off = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_not = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    return (f1_off + f1_not) / 2


# Macro-F1 of one column (one trick and share) averaged over the training seeds
def mean_f1(tables, column, draws):
    scores = []
    for t in tables:
        scores.append(macro_f1(t["label"].to_numpy(), t[column].to_numpy(), draws))
    return np.mean(scores, axis=0)


# How does MARBERT's lead change under each spelling trick?
#   gap    = macro-F1 of the big model - macro-F1 of the small model (averaged over training seeds)
#   change = gap on disguised tweets - gap on clean tweets (below 0: the lead shrinks, above 0: it grows)
# `clear` = the 95% range of change does not include 0. It covers the choice of test tweets, not of training seeds.
#   python src/gap_analysis.py --big marbert --small gru bilstm cnn_bilstm
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--big", default="marbert")
    parser.add_argument("--small", nargs="+", default=["gru", "bilstm", "cnn_bilstm"])
    parser.add_argument("--datasets", nargs="+", default=["osact4", "osact5", "lhsab"])
    parser.add_argument("--recipe", default="shared", help="only runs trained with this recipe")
    parser.add_argument("--rounds", type=int, default=1000)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        big = load(args.big, dataset, args.recipe)
        draws = bootstrap_draws(len(big[0]), args.rounds)

        # every column except the label is one (trick, share) version of the test set
        columns = []
        for c in big[0].columns:
            if c != "label":
                columns.append(c)

        # scores of the big model for every version
        big_f1 = {}
        for c in columns:
            big_f1[c] = mean_f1(big, c, draws)

        for name in args.small:
            small = load(name, dataset, args.recipe)
            small_f1 = {}
            for c in columns:
                small_f1[c] = mean_f1(small, c, draws)
            # the gap on the clean tweets is the starting point of every change
            clean_gap = big_f1["clean_0.0"] - small_f1["clean_0.0"]

            for c in columns:
                trick, share = c.rsplit("_", 1)  # e.g. "lookalike_0.5" -> "lookalike", "0.5"
                gap = big_f1[c] - small_f1[c]
                change = gap - clean_gap
                gap_low, gap_high = interval(gap)
                low, high = interval(change)
                # the change is clear when its whole range is on one side of 0
                clear = bool(low > 0 or high < 0)
                rows.append({"test_set": dataset, "small_model": name, "trick": trick, "share": float(share),
                             "big_f1": big_f1[c][0], "small_f1": small_f1[c][0],
                             "gap": gap[0], "gap_low": gap_low, "gap_high": gap_high,
                             "change": change[0], "change_low": low, "change_high": high,
                             "clear": clear, "seeds_big": len(big), "seeds_small": len(small)})

    table = pd.DataFrame(rows).round(4)
    # the main table keeps its old name, the others get the recipe in theirs
    if args.recipe == "shared":
        out = Path("results/tables/gap.csv")
    else:
        out = Path(f"results/tables/gap_{args.recipe}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table[["test_set", "small_model", "trick", "share", "gap", "change", "change_low", "change_high",
                 "clear"]].to_string(index=False))


if __name__ == "__main__":
    main()
