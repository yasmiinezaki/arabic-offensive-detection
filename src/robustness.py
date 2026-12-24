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

With --recognizer, every tweet is first repaired by the word recogniser (src/recognizer.py). Those results go to
  results/tables/robustness_recognizer_<variant>.csv and results/predictions/recognizer_<variant>/
(variant = the backoff, plus _keep with --keep-known and _real with --keep-real)
so the results without it are kept for comparison.
"""
import argparse
import glob
from pathlib import Path

import pandas as pd
import torch

from DataHandling.DataLoaders import PROCESSED_PATH, check_preprocessing
from DataHandling.embeddings import unk_rate
from DataHandling.fingerprint import check_disguised
from DataHandling.preprocess import normalise
from disguise import TEST_SEED, TRICKS, disguise
from metrics import compute
from models.base import BaseModel
from recognizer import BACKOFFS, Recognizer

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


def test_checkpoint(path, dataset, shares, seed, recognizer=None, backoff=None, predictions_dir=PREDICTIONS,
                    skip_check=False, keep_known=False, keep_real=False):
    df = pd.read_csv(f"{PROCESSED_PATH}/{dataset}_test.csv")
    raw, labels = df["raw"].fillna("").astype(str).tolist(), df["label"].tolist()
    model = BaseModel.load(path)
    check_preprocessing(model.cfg, path)
    if torch.cuda.is_available():
        model.to("cuda")

    clean = [normalise(t) for t in raw]
    versions = [("clean", 0.0, clean, 0.0)]
    raw_versions = [raw]  # the same tweets before cleaning: what the recogniser reads
    for trick in TRICKS:
        for share in shares:
            tweets, words_changed = disguise(raw, trick, share, seed)
            versions.append((trick, share, [normalise(t) for t in tweets], words_changed))
            raw_versions.append(tweets)
    if skip_check:
        print("  disguise check skipped (--skip-check): these tweets are not verified against the team's")
    elif shares == SHARES and seed == TEST_SEED:  # the team's test: make sure the tweets are the team's too
        check_disguised(f"{dataset}_test", [texts for _, _, texts, _ in versions])
    else:
        print("  other shares or seed than the team's: do not mix these scores with the report's")

    if recognizer:  # after the check, so the disguised tweets are still verified
        versions = [(trick, share, [normalise(t) for t in recognizer.correct(tweets, backoff, keep_known, keep_real)], words_changed)
                    for (trick, share, _, words_changed), tweets in zip(versions, raw_versions)]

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

    predictions_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(predictions_dir / f"{Path(path).stem}__{dataset}.csv", index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--datasets", nargs="+", default=["osact4", "osact5", "lhsab"])
    ap.add_argument("--shares", nargs="+", type=float, default=SHARES)
    ap.add_argument("--seed", type=int, default=TEST_SEED, help="seed of the disguises: keep it the same for all models")
    ap.add_argument("--recognizer", help="repair the tweets with this trained word recogniser first")
    ap.add_argument("--backoff", choices=BACKOFFS, default="pass", help="what to do with words it predicts as <unk>")
    ap.add_argument("--skip-check", action="store_true", help="do not compare the disguised tweets with the team's")
    ap.add_argument("--keep-known", action="store_true",
                    help="the recogniser leaves words already in its vocabulary unchanged")
    ap.add_argument("--keep-real", action="store_true",
                    help="the recogniser leaves words that are in its AraVec dictionary unchanged")
    args = ap.parse_args()

    recognizer, table, predictions_dir = None, TABLE, PREDICTIONS
    if args.recognizer:
        recognizer = Recognizer.load(args.recognizer)
        variant = args.backoff + ("_keep" if args.keep_known else "") + ("_real" if args.keep_real else "")
        table = TABLE.with_name(f"robustness_recognizer_{variant}.csv")
        predictions_dir = PREDICTIONS / f"recognizer_{variant}"

    # Expand wildcards here too, because Windows terminals don't do it.
    paths = sorted({p for pattern in args.checkpoints for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"No checkpoints found for {args.checkpoints}")
    table.parent.mkdir(parents=True, exist_ok=True)
    for path in paths:
        print(f"Testing {path}")
        for dataset in args.datasets:
            new = test_checkpoint(path, dataset, args.shares, args.seed, recognizer, args.backoff, predictions_dir,
                                  args.skip_check, args.keep_known, args.keep_real)
            if table.exists():
                old = pd.read_csv(table)
                same = (old["run"] == Path(path).stem) & (old["test_set"] == dataset)
                new = pd.concat([old[~same], new], ignore_index=True)
            new.to_csv(table, index=False)  # saved after every step, so a crash loses little


if __name__ == "__main__":
    main()
