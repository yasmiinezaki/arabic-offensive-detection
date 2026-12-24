"""Flow 3: continue training the clean OSACT 2022 models on disguised OSACT 2020 tweets.

Examples:
  python src/finetune.py "results/checkpoints/shared_osact5_cnn_bilstm_full_seed*.pt"
  python src/finetune.py "results/checkpoints/shared_osact5_cnn_bilstm_full_seed*.pt" --clean   # the control

Every OSACT 2020 training tweet gets one disguised copy (disguise_for_training in src/disguise.py). The model starts
from its clean weights and trains with the same settings as before (configs/). Disguised copies of the OSACT 2020 val
tweets pick the best epoch. Test tweets are never used here.
Small models keep their vocabulary, so a disguised word they do not know stays <unk>.

--clean fine-tunes on the clean OSACT 2020 tweets instead. It is the control: the model also learns OSACT 2020 itself
(its topics, 20% offensive instead of 35%), so the effect of the disguises = disguised fine-tune - clean fine-tune.

Writes
  results/checkpoints/<recipe>_osact5_<model>_full_seed<seed>.pt   recipe = finetuned (disguised) or finetunedclean
  results/runs/<same name>.json                                    settings, epochs, val scores
Test the new models with robustness.py. The clean model is not changed. A finished run is skipped (--again repeats it).
"""
import argparse
import glob
import json
import time
from pathlib import Path

import torch

from DataHandling.DataLoaders import check_preprocessing, load_splits, recipe_name
from DataHandling.fingerprint import check_data, check_disguised
from DataHandling.preprocess import normalise
from disguise import TRAIN_SEEDS, TRAIN_SHARES, TRAIN_TRICKS, disguise_for_training
from metrics import compute
from models.base import BaseModel
from run import RESULTS, set_seed
import trainer

FINETUNE_DATA = "osact4"  # OSACT 2020: tweets the clean models never saw


def finetune_splits(disguised):
    """OSACT 2020 train and val: column `text` = the tweets to fine-tune on (disguised or clean)."""
    fingerprints = {"data": check_data(FINETUNE_DATA)}
    splits = load_splits(FINETUNE_DATA)
    for split in ("train", "val"):
        df = splits[split]
        if disguised:
            raw = df["raw"].fillna("").astype(str).tolist()
            df["text"] = [normalise(t) for t in disguise_for_training(raw, split)]
            name = f"{FINETUNE_DATA}_{split}"
            fingerprints[name] = check_disguised(name, df["text"].tolist())
            changed = sum(a != b for a, b in zip(df["text"], df["tweet"])) / len(df)
            print(f"  {split}: {len(df)} tweets, {changed:.0%} differ from the clean ones")
        else:
            df["text"] = df["tweet"]
    return splits["train"], splits["val"], fingerprints


def finetune(path, disguised, again):
    model = BaseModel.load(path)
    cfg = model.cfg
    check_preprocessing(cfg, path)
    if "finetuned" in str(cfg.get("recipe")):
        print(f"Skipped {path}: it is already fine-tuned")
        return
    if cfg["dataset"] != "osact5" or str(cfg["train_size"]) != "full" or cfg.get("recipe") == "prelim":
        raise SystemExit(f"{path}: use the final clean runs only (osact5, full, shared recipe)")

    recipe = recipe_name("finetuned" if disguised else "finetunedclean")
    run_name = f"{recipe}_{cfg['dataset']}_{cfg['model']}_{cfg['train_size']}_seed{cfg['seed']}"
    checkpoint, details_file = RESULTS / "checkpoints" / f"{run_name}.pt", RESULTS / "runs" / f"{run_name}.json"
    if checkpoint.exists() and details_file.exists() and not again:
        print(f"Skipped {run_name}: already done (--again repeats it)")
        return

    print(f"Run: {run_name}  (starts from {Path(path).name}, fine-tunes on {'disguised' if disguised else 'clean'} "
          f"{FINETUNE_DATA})")
    check_data(cfg["dataset"])  # the clean training data must be the team's too
    train, val, fingerprints = finetune_splits(disguised)

    set_seed(cfg["seed"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    labels = val["label"].tolist()
    before = compute(labels, model.predict(val["text"].tolist()))["macro_f1"]
    start = time.time()
    epoch_log = trainer.train(model.net, model.encode, train["text"].tolist(), train["label"].tolist(),
                              val["text"].tolist(), labels, cfg, model.device)
    train_seconds = round(time.time() - start, 1)
    after = compute(labels, model.predict(val["text"].tolist()))["macro_f1"]

    model.cfg = {**cfg, "recipe": recipe, "finetune_dataset": FINETUNE_DATA, "finetune_disguised": disguised}
    for folder in ("runs", "checkpoints"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    details = {"run": run_name, "started_from": Path(path).stem, "config": model.cfg,
               "disguise": {"tricks": TRAIN_TRICKS, "shares": TRAIN_SHARES, "seeds": TRAIN_SEEDS} if disguised else None,
               "sizes": {"train": len(train), "val": len(val)}, "fingerprints": fingerprints,
               "train_seconds": train_seconds, "epochs": epoch_log,
               "val_macro_f1_before": before, "val_macro_f1_after": after}
    model.save(checkpoint)
    with open(details_file, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    print(f"  {FINETUNE_DATA} val macro-F1: {before} before -> {after} after fine-tuning")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--clean", action="store_true", help="the control: fine-tune on clean tweets")
    ap.add_argument("--again", action="store_true", help="repeat runs that are already finished")
    args = ap.parse_args()

    # Expand wildcards here too, because Windows terminals don't do it.
    paths = sorted({p for pattern in args.checkpoints for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"No checkpoints found for {args.checkpoints}: finish the clean runs first")
    for path in paths:
        finetune(path, not args.clean, args.again)


if __name__ == "__main__":
    main()
