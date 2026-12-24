"""Try the settings listed under `tune:` in a model's config and compare them on the val set.

  python src/tune.py --config configs/gru.yaml

Test scores are never computed here, so they cannot influence the choice.
Nothing is saved except one row per try in results/tables/tuning.csv (with the recipe name).
Afterwards, copy the winning values into the config and train the final models with run.py.
"""
import argparse
import itertools
from datetime import datetime
from pathlib import Path

import pandas as pd

import models
from DataHandling.DataLoaders import load_splits, recipe_name
from DataHandling.fingerprint import check_data
from run import load_config, set_seed

TABLE = Path("results/tables/tuning.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    cfg["recipe"] = recipe_name(cfg["recipe"])
    grid = cfg.get("tune")
    if not grid:
        raise SystemExit(f"{args.config} has no `tune:` section")
    check_data(cfg["dataset"])  # same tweets for every model
    splits = load_splits(cfg["dataset"])
    TABLE.parent.mkdir(parents=True, exist_ok=True)

    tries = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    results = []
    for i, setting in enumerate(tries, 1):
        print(f"Try {i}/{len(tries)}: {setting}")
        set_seed(cfg["seed"])
        model = models.get(cfg["model"])({**cfg, **setting})
        log = model.fit(splits["train"], splits["val"])
        best = max(log, key=lambda e: e["dev_macro_f1"])
        results.append((best["dev_macro_f1"], setting))
        row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "recipe": cfg["recipe"], "model": cfg["model"],
               "seed": cfg["seed"], "learning_rate": setting.get("learning_rate", cfg["learning_rate"]),
               "dropout": setting.get("dropout", cfg.get("dropout")),
               "val_macro_f1": best["dev_macro_f1"], "best_epoch": best["epoch"],
               "train_seconds": model.info["train_seconds"]}
        pd.DataFrame([row]).to_csv(TABLE, mode="a", header=not TABLE.exists(), index=False)

    print("\nVal macro-F1, best first:")
    for f1, setting in sorted(results, key=lambda r: r[0], reverse=True):
        print(f"  {f1}  {setting}")
    print(f"Now put the first setting in {args.config}")


if __name__ == "__main__":
    main()
