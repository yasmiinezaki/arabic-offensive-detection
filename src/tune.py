import argparse
import itertools
from datetime import datetime
from pathlib import Path

import models
from DataHandling.DataLoaders import load_splits, recipe_name
from utils import append_rows, load_config, set_seed

TABLE = Path("results/tables/tuning.csv")


# Try every combination of the values under `tune:` in the config, scored on the val set only
# (test scores are never computed here). Each try adds one row to results/tables/tuning.csv
#   python src/tune.py --config configs/gru.yaml
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    cfg["recipe"] = recipe_name(cfg["recipe"])
    grid = cfg["tune"]
    splits = load_splits(cfg["dataset"])

    # e.g. {learning_rate: [a, b], dropout: [c, d]} -> 4 settings
    tries = []
    for values in itertools.product(*grid.values()):
        tries.append(dict(zip(grid, values)))

    # train one model per setting, always with the same seed
    results = []
    for i, setting in enumerate(tries, 1):
        print(f"Try {i}/{len(tries)}: {setting}")
        set_seed(cfg["seed"])
        model = models.get(cfg["model"])({**cfg, **setting})
        log = model.fit(splits["train"], splits["val"])
        # the epoch with the highest val macro-F1 (the weights early stopping kept)
        best = log[0]
        for epoch in log:
            if epoch["dev_macro_f1"] > best["dev_macro_f1"]:
                best = epoch
        results.append((best["dev_macro_f1"], setting))

        # settings that are not tuned keep the value of the config
        row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "recipe": cfg["recipe"], "model": cfg["model"],
               "seed": cfg["seed"], "learning_rate": setting.get("learning_rate", cfg["learning_rate"]),
               "dropout": setting.get("dropout", cfg.get("dropout")),
               "val_macro_f1": best["dev_macro_f1"], "best_epoch": best["epoch"],
               "train_seconds": model.info["train_seconds"]}
        append_rows(TABLE, [row])  # saved after every try, so a crash loses little

    print("\nVal macro-F1, best first:")
    # sort on the score only, highest first
    for f1, setting in sorted(results, key=lambda r: r[0], reverse=True):
        print(f"  {f1}  {setting}")
    print(f"Now put the first setting in {args.config}")


if __name__ == "__main__":
    main()
