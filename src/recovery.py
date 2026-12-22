"""Flow 3: did fine-tuning on disguised OSACT 2020 tweets help, and which model gains most?

For every model, test set, trick and share (scores averaged over the training seeds):
  lost        = clean model on clean tweets - clean model on these tweets   (what the disguise cost, flow 2)
  gain        = fine-tuned on disguised tweets - clean model                 (flow 3 - flow 2)
  control     = fine-tuned on clean OSACT 2020 tweets - clean model          (only if the control runs exist)
  effect      = gain - control: what the disguises themselves added, without the effect of seeing OSACT 2020
  trick_seen  = True if the trick was used in fine-tuning, False if it is new to the model
  marbert_minus_this = MARBERT's effect (or gain, without the control) - this model's
In the `clean` rows, a value below 0 means that fine-tuning hurt normal tweets.
95% ranges: the same paired bootstrap over the test tweets as gap_analysis.py.

Example (after robustness.py on the clean and fine-tuned checkpoints):
  python src/recovery.py                         every model that is ready
  python src/recovery.py --models cnn_bilstm

Writes results/tables/recovery.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from disguise import TRAIN_TRICKS
from gap_analysis import PREDICTIONS, load, mean_f1

BIG = "marbert"


def has(recipe, model, dataset):
    return bool(list(PREDICTIONS.glob(f"{recipe}_osact5_{model}_full_seed*__{dataset}.csv")))


def interval(values):
    return np.percentile(values[1:], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gru", "bilstm", "cnn_bilstm", BIG])
    ap.add_argument("--datasets", nargs="+", default=["osact4", "osact5", "lhsab"])
    ap.add_argument("--rounds", type=int, default=1000)
    args = ap.parse_args()

    rows = []
    for dataset in args.datasets:
        models = [m for m in args.models if has("shared", m, dataset) and has("finetuned", m, dataset)]
        print(f"{dataset}: ready {models}, not ready {[m for m in args.models if m not in models]}")
        draws, labels, main_value = None, None, {}
        for model in sorted(models, key=lambda m: m != BIG):  # MARBERT first: the others are compared with it
            before = load(model, dataset, "osact5", "full", "shared")
            after = load(model, dataset, "osact5", "full", "finetuned")
            control = load(model, dataset, "osact5", "full", "finetunedclean") if has("finetunedclean", model, dataset) else None
            if draws is None:
                labels, n = before[0]["label"], len(before[0])
                # row 0 = the real test set, the other rows = bootstrap samples
                draws = np.vstack([np.arange(n), np.random.default_rng(1).integers(0, n, (args.rounds, n))])
            for tables in [after] + ([control] if control else []):
                assert all(t["label"].equals(labels) for t in before + tables), "different test tweets"
                assert len(tables) == len(before), f"{model}: {len(before)} clean seeds but {len(tables)} fine-tuned ones"
            clean = mean_f1(before, "clean_0.0", draws[:1])[0]
            for column in [c for c in before[0].columns if c != "label"]:
                trick, share = column.rsplit("_", 1)
                f1_before, f1_after = mean_f1(before, column, draws), mean_f1(after, column, draws)
                gain = f1_after - f1_before
                row = {"test_set": dataset, "model": model, "trick": trick, "share": float(share),
                       "trick_seen": trick in TRAIN_TRICKS, "f1_clean_model": f1_before[0],
                       "f1_finetuned": f1_after[0], "lost": clean - f1_before[0],
                       "gain": gain[0], **dict(zip(["gain_low", "gain_high"], interval(gain)))}
                value = gain
                if control:
                    f1_control = mean_f1(control, column, draws)
                    effect = f1_after - f1_control
                    row.update({"f1_control": f1_control[0], "control": f1_control[0] - f1_before[0],
                                "effect": effect[0], **dict(zip(["effect_low", "effect_high"], interval(effect)))})
                    value = effect
                low, high = interval(value)
                row["clear"] = bool(low > 0 or high < 0)  # of `effect` if the control exists, else of `gain`
                main_value[model, column] = value
                if model != BIG and (BIG, column) in main_value:
                    extra = main_value[BIG, column] - value
                    row["marbert_minus_this"] = extra[0]
                    row["marbert_minus_this_low"], row["marbert_minus_this_high"] = interval(extra)
                row["seeds"] = len(before)
                rows.append(row)
    if not rows:
        raise SystemExit("Nothing to compare: run robustness.py on the clean and the fine-tuned checkpoints first")
    table = pd.DataFrame(rows).round(4)
    out = Path("results/tables/recovery.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    show = [c for c in ["test_set", "model", "trick", "share", "trick_seen", "f1_clean_model", "f1_finetuned", "lost",
                        "gain", "control", "effect", "clear"] if c in table]
    print(table[show].to_string(index=False))


if __name__ == "__main__":
    main()
