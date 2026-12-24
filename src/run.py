import argparse
from datetime import datetime

import pandas as pd

import models
from DataHandling.DataLoaders import load_splits, recipe_name
from DataHandling.preprocess import normalise
from disguise import TRAIN_SEEDS, TRAIN_SHARES, TRAIN_TRICKS, disguise_for_training
from metrics import compute
from utils import RESULTS, append_rows, load_config, make_run_name, save_run, set_seed


# Flow 4: the clean tweets plus one disguised copy of each one, with the same label
def add_disguised_copies(df, split):
    raw_tweets = df["raw"].fillna("").astype(str).tolist()
    disguised = df.copy()
    # disguise the raw tweets, then clean them the same way as the normal ones
    texts = []
    for t in disguise_for_training(raw_tweets, split):
        texts.append(normalise(t))
    disguised["tweet"] = texts

    # count the copies that are not the same as their clean tweet
    changed = 0
    for new, old in zip(disguised["tweet"], df["tweet"]):
        if new != old:
            changed += 1
    changed = changed / max(1, len(df))
    print(f"  {split}: {len(df)} clean + {len(df)} disguised tweets ({changed:.0%} of the copies differ)")
    return pd.concat([df, disguised], ignore_index=True)


# Train one model with one config and seed, test it on every test set and save everything.
# --train_disguised (flow 4) trains a new model on the clean + disguised train tweets, the recipe becomes `disguised`
#   python src/run.py --config configs/gru.yaml --seed 2
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train_disguised", action="store_true", help="flow 4: train on clean + disguised tweets")
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    # flow 4 gets its own recipe name, so its runs are not mixed with the clean ones
    if args.train_disguised:
        cfg["recipe"] = "disguised"
        cfg["train_disguised"] = True
        cfg["train_disguise"] = {"tricks": TRAIN_TRICKS, "shares": TRAIN_SHARES, "seeds": TRAIN_SEEDS}
    cfg["recipe"] = recipe_name(cfg["recipe"])  # e.g. newprep-shared with PREPROCESSING=newprep
    set_seed(cfg["seed"])
    run_name = make_run_name(cfg)
    print(f"Run: {run_name}")

    splits = load_splits(cfg["dataset"], cfg.get("extra_test"))
    if cfg.get("train_disguised"):
        for split in ("train", "val"):
            splits[split] = add_disguised_copies(splits[split], split)

    # number of tweets in every split, e.g. "train=8000, val=2000, test=1000"
    sizes = {}
    for name, df in splits.items():
        sizes[name] = len(df)
    size_text = []
    for name, n in sizes.items():
        size_text.append(f"{name}={n}")
    print("  sizes: " + ", ".join(size_text))

    model = models.get(cfg["model"])(cfg)
    epoch_log = model.fit(splits["train"], splits["val"])
    train_seconds = model.info["train_seconds"]

    # every split except train and val is a test set
    scores = {}
    for name, df in splits.items():
        if name not in ("train", "val"):
            scores[name] = compute(df["label"].tolist(), model.predict(df["tweet"].tolist()))

    details = {"run": run_name, "config": cfg, "sizes": sizes, "train_seconds": train_seconds,
               "parameters": model.num_parameters(), "model_info": model.report(splits),
               "epochs": epoch_log, "scores": scores}
    save_run(run_name, details, model)

    # one row per test set in the table of all runs
    rows = []
    for name, s in scores.items():
        rows.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": run_name, "recipe": cfg["recipe"],
                     "dataset": cfg["dataset"], "model": cfg["model"], "train_size": cfg["train_size"],
                     "seed": cfg["seed"], "test_set": name, "macro_f1": s["macro_f1"],
                     "offensive_f1": s["offensive_f1"], "accuracy": s["accuracy"],
                     "parameters": details["parameters"], "train_seconds": train_seconds})
        print(f"  {name}: macro-F1 {s['macro_f1']}  offensive-F1 {s['offensive_f1']}")
    append_rows(RESULTS / "tables" / "runs.csv", rows)


if __name__ == "__main__":
    main()
