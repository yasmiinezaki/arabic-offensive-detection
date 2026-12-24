"""Word importance (the text version of Grad-CAM): which words push a model toward "offensive"?

Word removal (occlusion): remove one word at a time and measure how much the model's offensive probability drops.
  importance(word) = P(offensive | whole tweet) - P(offensive | tweet without that word)
It only needs the model's output, so it works the same way for the AraVec models and MARBERT, and one "word" means
the same thing for all of them (MARBERT's word pieces are grouped back into the word they came from).

For every offensive test tweet it compares the clean tweet with its disguised copy (the team's test copies:
same trick, share and seed as robustness.py), word by word, so we can see whether a model still relies on an
offensive word after it is disguised.

Example (the checkpoints must be on this computer; MARBERT: run it in the Kaggle notebook):
  python src/explain.py "results/checkpoints/shared_osact5_*_full_seed1.pt"
  python src/explain.py "results/checkpoints/finetuned_osact5_gru_full_seed1.pt" --dataset osact4

Writes (running it again for a checkpoint replaces its rows, so models can be added one at a time)
  results/tables/word_importance.csv            per run, test set and trick (summary below)
  results/tables/word_importance_examples.csv   word-by-word scores for a few fixed tweets (the same for every model)

Summary columns, over the offensive test tweets:
  p_clean, p_disguised      mean offensive probability, clean vs disguised tweet
  key_changed               tweets whose most important clean word was changed by the trick
  key_clean, key_disguised  mean importance of that word, clean vs disguised (the "is it still seen?" test)
  key_kept                  share of those tweets where the disguised word keeps at least half its importance
"""
import argparse
import glob
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from DataHandling.DataLoaders import check_preprocessing, load_splits
from DataHandling.preprocess import normalise
from disguise import _MARKS, _SKIP, _WORD, TEST_SEED, TRICKS, disguise
from models.base import BaseModel
from trainer import _logits

TABLE = Path("results/tables/word_importance.csv")
EXAMPLES = Path("results/tables/word_importance_examples.csv")
EXAMPLE_TRICKS = ["lookalike", "symbol", "space"]


def marked_disguise(tweets, trick, share, seed=TEST_SEED):
    """The same disguised tweets as disguise() (same random draws, in the same order), kept as pieces.

    Each tweet becomes a list of pieces [clean text, disguised text, kind]: kind is "word" for a word the
    model can lose (a removable unit), "changed" for a word the trick changed, "space" for whitespace.
    """
    rng = random.Random(f"{seed}-{trick}")
    out = []
    for tweet in tweets:
        pieces = []
        for part in _SKIP.split(_MARKS.sub("", tweet)):
            if _SKIP.fullmatch(part):
                pieces.append([part, part, "word"])
                continue
            at = 0
            for match in _WORD.finditer(part):
                _add_plain(pieces, part[at:match.start()])
                pick, r = rng.random(), rng.random()  # the same two draws per word as disguise()
                new = TRICKS[trick](match.group(), r) if pick < share else None
                pieces.append([match.group(), new, "changed"] if new is not None else
                              [match.group(), match.group(), "word"])
                at = match.end()
            _add_plain(pieces, part[at:])
        out.append(pieces)
    return out


def _add_plain(pieces, text):
    """Text between Arabic words (short words, emojis, punctuation): one unit per whitespace-separated token.
    Whitespace is kept exactly, so the joined pieces are the same text as disguise() makes."""
    for token in re.split(r"(\s+)", text):
        if token:
            pieces.append([token, token, "space" if token.isspace() else "word"])


def join(pieces, version, drop=None):
    """Clean (version 0) or disguised (version 1) text, optionally without unit `drop`."""
    return "".join(" " if i == drop else p[version] for i, p in enumerate(pieces))


@torch.no_grad()
def offensive_probability(model, texts, batch_size=256):
    model.net.eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        batch = [normalise(t) or "." for t in texts[i:i + batch_size]]  # "." keeps an emptied tweet valid
        encoded = {k: v.to(model.device) for k, v in model.encode(batch).items()}
        probs += torch.softmax(_logits(model.net(**encoded)).float(), -1)[:, 1].cpu().tolist()
    return np.array(probs)


def importances(model, tweets):
    """Per tweet: (P clean, P disguised, unit indices, importance clean, importance disguised)."""
    texts, owners = [], []
    for t, pieces in enumerate(tweets):
        units = [i for i, p in enumerate(pieces) if p[2] != "space"]
        for version in (0, 1):
            texts.append(join(pieces, version))
            owners.append((t, version, None))
            for u in units:
                texts.append(join(pieces, version, drop=u))
                owners.append((t, version, u))
    probs = offensive_probability(model, texts)
    full, dropped = {}, {}
    for (t, version, u), p in zip(owners, probs):
        if u is None:
            full[t, version] = p
        else:
            dropped.setdefault((t, version), []).append(p)
    result = []
    for t, pieces in enumerate(tweets):
        units = [i for i, p in enumerate(pieces) if p[2] != "space"]
        result.append((full[t, 0], full[t, 1], units,
                       full[t, 0] - np.array(dropped.get((t, 0), [])),
                       full[t, 1] - np.array(dropped.get((t, 1), []))))
    return result


def example_ids(tweets, count):
    """Fixed example tweets (the same for every model): 5-14 units, at least one changed word."""
    ids = []
    for t, pieces in enumerate(tweets):
        units = [p for p in pieces if p[2] != "space"]
        if 5 <= len(units) <= 14 and any(p[2] == "changed" for p in units):
            ids.append(t)
        if len(ids) == count:
            break
    return ids


def explain(path, dataset, tricks, share, examples):
    model = BaseModel.load(path)
    check_preprocessing(model.cfg, path)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(path).stem
    test = load_splits(dataset)["test"]
    raw = test.loc[test["label"] == 1, "raw"].fillna("").astype(str).tolist()
    print(f"{run} on {dataset}: {len(raw)} offensive test tweets")
    rows, example_rows = [], []
    for trick in tricks:
        tweets = marked_disguise(raw, trick, share)
        expected = disguise(raw, trick, share)[0]
        assert [join(p, 1) for p in tweets] == expected, "disguised tweets differ from robustness.py's"
        scored = importances(model, tweets)
        key_clean, key_disguised = [], []
        for pieces, (_, _, units, clean, disguised) in zip(tweets, scored):
            if len(units) == 0:
                continue
            key = int(np.argmax(clean))
            if pieces[units[key]][2] == "changed":
                key_clean.append(clean[key])
                key_disguised.append(disguised[key])
        key_clean, key_disguised = np.array(key_clean), np.array(key_disguised)
        strong = key_clean > 0.05  # the word really mattered on the clean tweet
        rows.append({"run": run, "recipe": model.cfg.get("recipe"), "model": model.cfg["model"],
                     "train_seed": model.cfg["seed"], "test_set": dataset, "trick": trick, "share": share,
                     "tweets": len(tweets),
                     "p_clean": round(float(np.mean([s[0] for s in scored])), 4),
                     "p_disguised": round(float(np.mean([s[1] for s in scored])), 4),
                     "key_changed": int(len(key_clean)),
                     "key_clean": round(float(key_clean.mean()), 4) if len(key_clean) else None,
                     "key_disguised": round(float(key_disguised.mean()), 4) if len(key_clean) else None,
                     "key_kept": round(float(np.mean(key_disguised[strong] >= 0.5 * key_clean[strong])), 4)
                     if strong.any() else None})
        print(f"  {trick}: P(offensive) {rows[-1]['p_clean']} -> {rows[-1]['p_disguised']}; "
              f"key word changed in {rows[-1]['key_changed']} tweets, importance "
              f"{rows[-1]['key_clean']} -> {rows[-1]['key_disguised']}, kept in {rows[-1]['key_kept']}")
        if trick in EXAMPLE_TRICKS:
            for t in example_ids(tweets, examples):
                pieces = tweets[t]
                p_clean, p_disguised, units, clean, disguised = scored[t]
                example_rows.append({"run": run, "model": model.cfg["model"], "recipe": model.cfg.get("recipe"),
                                     "train_seed": model.cfg["seed"], "test_set": dataset, "trick": trick,
                                     "share": share, "tweet": t,
                                     "words_clean": json.dumps([pieces[u][0] for u in units], ensure_ascii=False),
                                     "words_disguised": json.dumps([pieces[u][1] for u in units], ensure_ascii=False),
                                     "changed": json.dumps([pieces[u][2] == "changed" for u in units]),
                                     "importance_clean": json.dumps([round(float(v), 4) for v in clean]),
                                     "importance_disguised": json.dumps([round(float(v), 4) for v in disguised]),
                                     "p_clean": round(float(p_clean), 4), "p_disguised": round(float(p_disguised), 4)})
    return rows, example_rows


def save(path, rows, key):
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        done = set(map(tuple, new[key].drop_duplicates().values.tolist()))
        old = old[[tuple(v) not in done for v in old[key].values.tolist()]]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--dataset", default="osact5", help="test set: osact5, osact4 or lhsab")
    ap.add_argument("--tricks", nargs="+", default=["lookalike", "symbol", "space", "digit", "swap"])
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--examples", type=int, default=6, help="example tweets per trick")
    args = ap.parse_args()
    paths = sorted({p for pattern in args.checkpoints for p in glob.glob(pattern)})  # Windows: expand here
    if not paths:
        raise SystemExit(f"No checkpoints found for {args.checkpoints}")
    for path in paths:
        rows, example_rows = explain(path, args.dataset, args.tricks, args.share, args.examples)
        save(TABLE, rows, ["run", "test_set"])
        if example_rows:
            save(EXAMPLES, example_rows, ["run", "test_set"])
    print(f"-> {TABLE}, {EXAMPLES}")


if __name__ == "__main__":
    main()
