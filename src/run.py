"""Train and test one model with one setting. The only script anyone needs to run.

Examples:
  python src/run.py --config configs/my_model.yaml
  python src/run.py --config configs/my_model.yaml --seed 2 --train_size 500
  python src/run.py --config configs/my_model.yaml --dataset osact4

Results:
  results/tables/runs.csv                        one row per run (all models together)
  results/runs/<run_name>.json                   full details, confusion matrices, epoch log
  results/checkpoints/<run_name>.pt              saved model (used by benchmark.py)

Run name: <recipe>_<dataset>_<model>_<train_size>_seed<seed>, e.g. shared_osact5_bilstm_full_seed1.
The recipe (configs/base.yaml) tells which training settings the run followed.
"""
import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from DataHandling.DataLoaders import limit_data, load_splits
from DataHandling.fingerprint import check_data
import models
from metrics import compute

RESULTS = Path("results")


def load_config(path, overrides):
    with open("configs/base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(path, encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Same seed -> same result on GPU too (cuDNN otherwise picks fast but random algorithms).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--train_size")
    ap.add_argument("--val_size")
    ap.add_argument("--dataset")
    args = ap.parse_args()
    cfg = load_config(args.config, {"seed": args.seed, "train_size": args.train_size,
                                    "val_size": args.val_size, "dataset": args.dataset})
    set_seed(cfg["seed"])
    run_name = f"{cfg['recipe']}_{cfg['dataset']}_{cfg['model']}_{cfg['train_size']}_seed{cfg['seed']}"
    print(f"Run: {run_name}")

    data_fingerprints = check_data(cfg["dataset"], cfg.get("extra_test"))  # same tweets for every model

    # low-data runs: stratified samples of train (and val), different per seed
    splits = load_splits(cfg["dataset"], cfg.get("extra_test"))
    splits = limit_data(splits, cfg["train_size"], cfg.get("val_size", "auto"), cfg["seed"])
    sizes = {k: len(v) for k, v in splits.items()}
    print("  sizes: " + ", ".join(f"{k}={n}" for k, n in sizes.items()))

    model = models.get(cfg["model"])(cfg)
    epoch_log = model.fit(splits["train"], splits["val"])
    train_seconds = model.info["train_seconds"]

    scores = {name: compute(df["label"].tolist(), model.predict(df["tweet"].tolist()))
              for name, df in splits.items() if name not in ("train", "val")}

    for folder in ("tables", "runs", "checkpoints"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)

    details = {"run": run_name, "config": cfg, "sizes": sizes, "data_fingerprints": data_fingerprints,
               "train_seconds": train_seconds,
               "parameters": model.num_parameters(), "model_info": model.report(splits),
               "epochs": epoch_log, "scores": scores}
    with open(RESULTS / "runs" / f"{run_name}.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    model.save(RESULTS / "checkpoints" / f"{run_name}.pt")

    rows = [{"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": run_name, "recipe": cfg["recipe"],
             "dataset": cfg["dataset"], "model": cfg["model"], "train_size": cfg["train_size"],
             "seed": cfg["seed"], "test_set": name, "macro_f1": s["macro_f1"],
             "offensive_f1": s["offensive_f1"], "accuracy": s["accuracy"],
             "parameters": details["parameters"], "train_seconds": train_seconds}
            for name, s in scores.items()]
    table = RESULTS / "tables" / "runs.csv"
    pd.DataFrame(rows).to_csv(table, mode="a", header=not table.exists(), index=False)

    for name, s in scores.items():
        print(f"  {name}: macro-F1 {s['macro_f1']}  offensive-F1 {s['offensive_f1']}")


if __name__ == "__main__":
    main()
