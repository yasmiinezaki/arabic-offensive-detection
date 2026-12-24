import argparse
from pathlib import Path

import pandas as pd

from disguise import TRAIN_TRICKS
from gap_analysis import bootstrap_draws, interval, load, mean_f1
from utils import PREDICTIONS

BIG = "marbert"


# True if robustness.py has saved predictions for this recipe, model and test set
def has(recipe, model, dataset):
    files = list(PREDICTIONS.glob(f"{recipe}_osact5_{model}_full_seed*__{dataset}.csv"))
    return len(files) > 0


# Flow 3: did fine-tuning on disguised OSACT 2020 tweets help, and which model gains most?
# For every model, test set, trick and share (scores averaged over the training seeds):
#   lost     = clean model on clean tweets - clean model on these tweets   (what the disguise cost)
#   gain     = fine-tuned on disguised tweets - clean model
#   control  = fine-tuned on clean OSACT 2020 tweets - clean model         (only if the control runs exist)
#   effect   = gain - control: what the disguises themselves added
#   marbert_minus_this = MARBERT's effect (or gain, without the control) - this model's
# In the `clean` rows, a value below 0 means fine-tuning hurt normal tweets.
#   python src/recovery.py [--models cnn_bilstm]
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gru", "bilstm", "cnn_bilstm", BIG])
    parser.add_argument("--datasets", nargs="+", default=["osact4", "osact5", "lhsab"])
    parser.add_argument("--rounds", type=int, default=1000)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        # a model is ready when both its clean and its fine-tuned predictions exist
        ready = []
        not_ready = []
        for m in args.models:
            if has("shared", m, dataset) and has("finetuned", m, dataset):
                ready.append(m)
            else:
                not_ready.append(m)
        print(f"{dataset}: ready {ready}, not ready {not_ready}")
        draws = None
        main_value = {}  # (model, column) -> effect (or gain), to compare every model with MARBERT

        # MARBERT first (False sorts before True), so the others can be compared with it
        for model in sorted(ready, key=lambda m: m != BIG):
            before = load(model, dataset, "shared")
            after = load(model, dataset, "finetuned")
            # the control runs are optional
            control = None
            if has("finetunedclean", model, dataset):
                control = load(model, dataset, "finetunedclean")
            # the draws are made once per test set and used for every model
            if draws is None:
                draws = bootstrap_draws(len(before[0]), args.rounds)

            # score of the clean model on the clean tweets (draws[:1] = the real test set only)
            clean = mean_f1(before, "clean_0.0", draws[:1])[0]

            # every column except the label is one (trick, share) version of the test set
            columns = []
            for c in before[0].columns:
                if c != "label":
                    columns.append(c)

            for column in columns:
                trick, share = column.rsplit("_", 1)  # e.g. "lookalike_0.5" -> "lookalike", "0.5"
                f1_before = mean_f1(before, column, draws)
                f1_after = mean_f1(after, column, draws)
                gain = f1_after - f1_before
                gain_low, gain_high = interval(gain)
                row = {"test_set": dataset, "model": model, "trick": trick, "share": float(share),
                       "trick_seen": trick in TRAIN_TRICKS, "f1_clean_model": f1_before[0],
                       "f1_finetuned": f1_after[0], "lost": clean - f1_before[0],
                       "gain": gain[0], "gain_low": gain_low, "gain_high": gain_high}

                # with the control the main value is the effect, without it the gain
                value = gain
                if control:
                    f1_control = mean_f1(control, column, draws)
                    effect = f1_after - f1_control
                    effect_low, effect_high = interval(effect)
                    row.update({"f1_control": f1_control[0], "control": f1_control[0] - f1_before[0],
                                "effect": effect[0], "effect_low": effect_low, "effect_high": effect_high})
                    value = effect
                low, high = interval(value)
                # clear when the whole range of the main value is on one side of 0
                row["clear"] = bool(low > 0 or high < 0)

                main_value[model, column] = value
                # compare with MARBERT when MARBERT was ready on this test set
                if model != BIG and (BIG, column) in main_value:
                    extra = main_value[BIG, column] - value
                    row["marbert_minus_this"] = extra[0]
                    row["marbert_minus_this_low"], row["marbert_minus_this_high"] = interval(extra)
                row["seeds"] = len(before)
                rows.append(row)

    # no model was ready on any test set
    if not rows:
        raise SystemExit("Nothing to compare: run robustness.py on the clean and the fine-tuned checkpoints first")
    table = pd.DataFrame(rows).round(4)
    out = Path("results/tables/recovery.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    # print only the main columns (control and effect are missing without the control runs)
    show = []
    for c in ["test_set", "model", "trick", "share", "trick_seen", "f1_clean_model", "f1_finetuned", "lost",
              "gain", "control", "effect", "clear"]:
        if c in table:
            show.append(c)
    print(table[show].to_string(index=False))


if __name__ == "__main__":
    main()
