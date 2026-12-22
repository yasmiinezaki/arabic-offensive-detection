"""Test saved models on disguised copies of the test tweets. No training.

Works for the models trained on clean tweets (run.py) and for the fine-tuned ones (finetune.py).

Example:
  python src/robustness.py "results/checkpoints/shared_osact5_*_full_seed*.pt"

For each checkpoint and test set: scores on the clean tweets, then on every trick (src/disguise.py)
at every share of changed words. Every model gets exactly the same disguised tweets.

Writes
  results/tables/robustness.csv               one row per checkpoint, test set, trick and share
  results/predictions/<run>__<test set>.csv   the prediction for every tweet (used by gap_analysis.py)
Running it again for a checkpoint replaces its old rows, so models can be added one at a time.
"""
import argparse
import glob
from pathlib import Path

import pandas as pd
import torch

from DataHandling.embeddings import unk_rate
from DataHandling.fingerprint import check_disguised
from DataHandling.preprocess import normalise
from disguise import TEST_SEED, TRICKS, disguise
from metrics import compute
from models.base import BaseModel

TABLE = Path("results/tables/robustness.csv")
PREDICTIONS = Path("results/predictions")
SHARES = [0.2, 0.5]


def token_stats(model, texts):
    """How the model sees the words: <unk> share (AraVec models) or word pieces per tweet (BERT models)."""
    out = {"unk_rate": None, "pieces_per_tweet": None}
    if hasattr(model, "vocab"):
        out["unk_rate"] = unk_rate(texts, model.vocab)
    elif hasattr(model, "tokenizer"):
        out["pieces_per_tweet"] = round(sum(len(model.tokenizer.tokenize(t)) for t in texts) / len(texts), 2)
    return out


def test_checkpoint(path, dataset, shares, seed):
    df = pd.read_csv(f"data/processed/{dataset}_test.csv")
    raw, labels = df["raw"].fillna("").astype(str).tolist(), df["label"].tolist()
    model = BaseModel.load(path)
    if torch.cuda.is_available():
        model.to("cuda")

    clean = [normalise(t) for t in raw]
    versions = [("clean", 0.0, clean, 0.0)]
    for trick in TRICKS:
        for share in shares:
            tweets, words_changed = disguise(raw, trick, share, seed)
            versions.append((trick, share, [normalise(t) for t in tweets], words_changed))
    if shares == SHARES and seed == TEST_SEED:  # the team's test: make sure the tweets are the team's too
        check_disguised(f"{dataset}_test", [texts for _, _, texts, _ in versions])
    else:
        print("  other shares or seed than the team's: do not mix these scores with the report's")

    rows, predictions = [], {"label": labels}
    for trick, share, texts, words_changed in versions:
        pred = model.predict(texts)
        predictions[f"{trick}_{share}"] = pred
        scores = compute(labels, pred)
        scores.pop("confusion_matrix")
        rows.append({"run": Path(path).stem, "recipe": model.cfg.get("recipe", "prelim"),
                     "model": model.cfg["model"], "train_seed": model.cfg["seed"],
                     "test_set": dataset, "trick": trick, "share": share, **scores,
                     "drop": round(rows[0]["macro_f1"] - scores["macro_f1"], 4) if rows else 0.0,
                     "words_changed": round(words_changed, 3),
                     # share of tweets that still differ after cleaning, i.e. what normalise() did not undo
                     "tweets_changed": round(sum(a != b for a, b in zip(clean, texts)) / len(clean), 3),
                     **token_stats(model, texts)})
        print(f"  {dataset} {trick} {share}: macro-F1 {scores['macro_f1']}")

    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(PREDICTIONS / f"{Path(path).stem}__{dataset}.csv", index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--datasets", nargs="+", default=["osact4", "osact5", "lhsab"])
    ap.add_argument("--shares", nargs="+", type=float, default=SHARES)
    ap.add_argument("--seed", type=int, default=TEST_SEED, help="seed of the disguises: keep it the same for all models")
    args = ap.parse_args()

    # Expand wildcards here too, because Windows terminals don't do it.
    paths = sorted({p for pattern in args.checkpoints for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"No checkpoints found for {args.checkpoints}")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    for path in paths:
        print(f"Testing {path}")
        for dataset in args.datasets:
            new = test_checkpoint(path, dataset, args.shares, args.seed)
            if TABLE.exists():
                old = pd.read_csv(TABLE)
                same = (old["run"] == Path(path).stem) & (old["test_set"] == dataset)
                new = pd.concat([old[~same], new], ignore_index=True)
            new.to_csv(TABLE, index=False)  # saved after every step, so a crash loses little


if __name__ == "__main__":
    main()
