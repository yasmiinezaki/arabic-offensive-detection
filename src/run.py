"""Train and test one model with one setting. The only script anyone needs to run.

Examples:
  python src/run.py --config configs/my_model.yaml
  python src/run.py --config configs/my_model.yaml --seed 2 --train_size 500
  python src/run.py --config configs/my_model.yaml --dataset osact4

Results:
  results/tables/runs.csv                        one row per run (all models together)
  results/runs/<run_name>.json                   full details, confusion matrices, epoch log
  results/checkpoints/<run_name>.pt              saved model (used by benchmark.py)
"""
import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from DataHandling.embeddings import build_vocab
from DataHandling.DataLoaders import get_embedding, get_loaders
import models
from data import load_splits
from metrics import compute

RESULTS = Path("results")


def load_config(path, overrides):
    cfg = yaml.safe_load(open("configs/base.yaml"))
    cfg.update(yaml.safe_load(open(path)))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--train_size")
    ap.add_argument("--dataset")
    args = ap.parse_args()
    cfg = load_config(args.config, {"seed": args.seed, "train_size": args.train_size,
                                    "dataset": args.dataset})
    set_seed(cfg["seed"])
    run_name = f"{cfg['dataset']}_{cfg['model']}_{cfg['train_size']}_seed{cfg['seed']}"
    print(f"Run: {run_name}")

    splits = load_splits(cfg["dataset"])
    vocab = build_vocab(splits["train"]["tweet"])
    embedding, oov_rate = get_embedding(vocab, cfg["dataset"])
    print(f"vocab size: {len(vocab)}, OOV rate: {oov_rate:.2%}")
    loaders = get_loaders(splits, vocab, cfg["max_len"], cfg["batch_size"])

    
    print("  sizes: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))

    model = models.get(cfg["model"])(cfg)
    start = time.time()
    epoch_log = model.fit(splits["train"], splits["dev"])
    train_seconds = round(time.time() - start, 1)

    scores = {name: compute(df["label"].tolist(), model.predict(df["tweet"].tolist()))
              for name, df in splits.items() if name not in ("train", "dev")}

    for folder in ("tables", "runs", "checkpoints"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    model.save(RESULTS / "checkpoints" / f"{run_name}.pt")

    details = {"run": run_name, "config": cfg, "train_seconds": train_seconds,
               "parameters": model.num_parameters(), "epochs": epoch_log, "scores": scores}
    json.dump(details, open(RESULTS / "runs" / f"{run_name}.json", "w"), indent=2,
              ensure_ascii=False)

    rows = [{"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": run_name,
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
