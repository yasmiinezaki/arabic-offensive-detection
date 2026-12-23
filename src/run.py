"""Train and test one model with one setting. The only script anyone needs to run.

Examples:
  python src/run.py --config configs/my_model.yaml
  python src/run.py --config configs/my_model.yaml --seed 2 --train_size 500
  python src/run.py --config configs/my_model.yaml --dataset osact4
  python src/run.py --config configs/my_model.yaml --train_disguised   # flow 4: train from scratch with disguises

Results:
  results/tables/runs.csv                        one row per run (all models together)
  results/runs/<run_name>.json                   full details, confusion matrices, epoch log
  results/checkpoints/<run_name>.pt              saved model (used by benchmark.py)

Run name: <recipe>_<dataset>_<model>_<train_size>_seed<seed>, e.g. shared_osact5_bilstm_full_seed1.
The recipe (configs/base.yaml) tells which training settings the run followed.

--train_disguised (flow 4): a NEW model is trained from scratch on every train tweet twice, clean and as one
disguised copy (disguise_for_training in src/disguise.py: look-alike, dot or space at 20% or 50%; digit and swap
stay unseen). The val set is doubled the same way and picks the best epoch. Same settings as the clean runs,
so the only difference is the training tweets. The recipe becomes `disguised` (e.g. disguised_osact5_gru_full_seed1).
Unlike fine-tuning (flow 3), the vocabulary is built from the disguised tweets too, so a disguised form seen at
least twice becomes a known word. Test with robustness.py as usual.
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
from DataHandling.preprocess import normalise
from disguise import TRAIN_SEEDS, TRAIN_SHARES, TRAIN_TRICKS, disguise_for_training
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


def add_disguised_copies(df, split):
    """The clean tweets plus one disguised copy of each (same label)."""
    copy = df.copy()
    copy["tweet"] = [normalise(t) for t in disguise_for_training(df["raw"].fillna("").astype(str).tolist(), split)]
    changed = sum(a != b for a, b in zip(copy["tweet"], df["tweet"])) / max(1, len(df))
    print(f"  {split}: {len(df)} clean + {len(df)} disguised tweets ({changed:.0%} of the copies differ)")
    return pd.concat([df, copy], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--train_size")
    ap.add_argument("--val_size")
    ap.add_argument("--dataset")
    ap.add_argument("--train_disguised", action="store_true", help="flow 4: train on clean + disguised tweets")
    args = ap.parse_args()
    cfg = load_config(args.config, {"seed": args.seed, "train_size": args.train_size,
                                    "val_size": args.val_size, "dataset": args.dataset})
    if args.train_disguised:
        cfg.update({"recipe": "disguised", "train_disguised": True,
                    "train_disguise": {"tricks": TRAIN_TRICKS, "shares": TRAIN_SHARES, "seeds": TRAIN_SEEDS}})
    set_seed(cfg["seed"])
    run_name = f"{cfg['recipe']}_{cfg['dataset']}_{cfg['model']}_{cfg['train_size']}_seed{cfg['seed']}"
    print(f"Run: {run_name}")

    data_fingerprints = check_data(cfg["dataset"], cfg.get("extra_test"))  # same tweets for every model

    # low-data runs: stratified samples of train (and val), different per seed
    splits = load_splits(cfg["dataset"], cfg.get("extra_test"))
    splits = limit_data(splits, cfg["train_size"], cfg.get("val_size", "auto"), cfg["seed"])
    if cfg.get("train_disguised"):
        for split in ("train", "val"):
            splits[split] = add_disguised_copies(splits[split], split)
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
