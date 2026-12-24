import argparse
from pathlib import Path

import pandas as pd

from DataHandling.DataLoaders import PROCESSED_PATH, check_preprocessing
from DataHandling.embeddings import unk_rate
from DataHandling.preprocess import normalise
from disguise import TEST_SEED, TRICKS, disguise
from metrics import compute
from models.base import BaseModel
from recognizer import BACKOFFS, Recognizer
from utils import PREDICTIONS, find_files

TABLE = Path("results/tables/robustness.csv")
SHARES = [0.2, 0.5]


# How the model sees the words: share of <unk> words (AraVec models) or word pieces per tweet (MARBERT)
def token_stats(model, texts):
    out = {"unk_rate": None, "pieces_per_tweet": None}
    # AraVec models have a vocabulary, MARBERT has a tokenizer
    if hasattr(model, "vocab"):
        out["unk_rate"] = unk_rate(texts, model.vocab)
    elif hasattr(model, "tokenizer"):
        pieces = 0
        for t in texts:
            pieces += len(model.tokenizer.tokenize(t))
        out["pieces_per_tweet"] = round(pieces / len(texts), 2)
    return out


# Every version of the raw test tweets: first the clean ones, then every trick at every share.
# Each version is (trick, share, tweets, share of words changed)
def test_versions(raw, shares, seed):
    versions = [("clean", 0.0, raw, 0.0)]
    for trick in TRICKS:
        for share in shares:
            tweets, words_changed = disguise(raw, trick, share, seed)
            versions.append((trick, share, tweets, words_changed))
    return versions


# Score one saved model on every version of one test set. Returns one row per version and saves the prediction
# of every tweet in <predictions_dir>/<run>__<test set>.csv (gap_analysis.py and recovery.py read them).
# With a recogniser, every version (the clean one too) is repaired first.
def test_checkpoint(path, dataset, shares, seed, recognizer=None, predictions_dir=PREDICTIONS, backoff="pass",
                    keep_real=False):
    df = pd.read_csv(f"{PROCESSED_PATH}/{dataset}_test.csv")
    raw = df["raw"].fillna("").astype(str).tolist()
    labels = df["label"].tolist()
    model = BaseModel.load(path)
    check_preprocessing(model.cfg, path)

    # the clean tweets as the model sees them, to count what each trick changed
    clean = []
    for t in raw:
        clean.append(normalise(t))

    rows = []
    predictions = {"label": labels}
    for trick, share, tweets, words_changed in test_versions(raw, shares, seed):
        # repair the words first when a recogniser is given
        if recognizer:
            tweets = recognizer.correct(tweets, backoff, keep_real)
        texts = []
        for t in tweets:
            texts.append(normalise(t))
        pred = model.predict(texts)
        predictions[f"{trick}_{share}"] = pred

        scores = compute(labels, pred)
        scores.pop("confusion_matrix")
        # drop = how much lower than the clean score (the first row, so 0 for the clean row itself)
        drop = 0.0
        if rows:
            drop = round(rows[0]["macro_f1"] - scores["macro_f1"], 4)

        # share of tweets that still differ after cleaning, i.e. what normalise() did not undo
        changed = 0
        for before, after in zip(clean, texts):
            if before != after:
                changed += 1
        tweets_changed = round(changed / len(clean), 3)

        rows.append({"run": Path(path).stem, "recipe": model.cfg.get("recipe", "prelim"),
                     "model": model.cfg["model"], "train_seed": model.cfg["seed"],
                     "test_set": dataset, "trick": trick, "share": share, **scores, "drop": drop,
                     "words_changed": round(words_changed, 3), "tweets_changed": tweets_changed,
                     **token_stats(model, texts)})
        print(f"  {dataset} {trick} {share}: macro-F1 {scores['macro_f1']}")

    predictions_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(predictions_dir / f"{Path(path).stem}__{dataset}.csv", index=False)
    return pd.DataFrame(rows)


# Test saved models (clean, fine-tuned or flow 4) on the clean and disguised test tweets. No training.
# Running it again for a checkpoint replaces its old rows in the table, so models can be added one at a time.
# With --recognizer the results go to robustness_<variant>.csv and predictions/<variant>/
# (variant = the recogniser's name and the backoff, plus _real with --keep-real)
#   python src/robustness.py "results/checkpoints/shared_osact5_*_full_seed*.pt"
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--datasets", nargs="+", default=["osact4", "osact5", "lhsab"])
    parser.add_argument("--shares", nargs="+", type=float, default=SHARES)
    parser.add_argument("--seed", type=int, default=TEST_SEED, help="seed of the disguises: the same for all models")
    parser.add_argument("--recognizer", help="repair the tweets with this trained word recogniser first")
    parser.add_argument("--backoff", choices=BACKOFFS, default="pass", help="what to do with words predicted as <unk>")
    parser.add_argument("--keep-real", action="store_true",
                        help="the recogniser leaves words that are in its AraVec dictionary unchanged")
    args = parser.parse_args()

    recognizer = None
    table = TABLE
    predictions_dir = PREDICTIONS
    # with a recogniser the results go to their own table and folder, named after the recogniser and the backoff,
    # e.g. robustness_recognizer_osact5_seed1_dictionary_real.csv, so two recognisers never overwrite each other
    if args.recognizer:
        recognizer = Recognizer.load(args.recognizer)
        variant = Path(args.recognizer).stem + "_" + args.backoff
        if args.keep_real:
            variant += "_real"
        table = TABLE.with_name(f"robustness_{variant}.csv")
        predictions_dir = PREDICTIONS / variant

    paths = find_files(args.checkpoints)
    if not paths:
        raise SystemExit(f"No checkpoints found for {args.checkpoints}")
    table.parent.mkdir(parents=True, exist_ok=True)
    for path in paths:
        print(f"Testing {path}")
        for dataset in args.datasets:
            new = test_checkpoint(path, dataset, args.shares, args.seed, recognizer, predictions_dir, args.backoff,
                                  args.keep_real)
            # replace the old rows of this checkpoint and test set, keep all the others
            if table.exists():
                old = pd.read_csv(table)
                same = (old["run"] == Path(path).stem) & (old["test_set"] == dataset)
                new = pd.concat([old[~same], new], ignore_index=True)
            new.to_csv(table, index=False)  # saved after every step, so a crash loses little


if __name__ == "__main__":
    main()
