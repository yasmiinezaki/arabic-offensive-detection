"""Are disguised OFFENSIVE words still caught? (not any disguised word: only offensive ones)

For every offensive test tweet, take each offensive word that the trick disguised and ask, using word removal
(the same importance as explain.py: P(offensive | tweet) - P(offensive | tweet without the word)):
  uses      the word pushes the model toward "offensive": importance >= 0.10
            (removing it lowers the offensive probability by at least 10 points)
  flagged   the tweet is predicted offensive (P >= 0.5)
  caught    both: the tweet is flagged AND this word helps flag it
  carried   the word alone carried the tweet (importance >= 0.30 on the clean tweet): is the disguised tweet
            still flagged?
Each is measured on the clean tweet (the same word, not disguised) and on the disguised tweet, so
clean -> disguised shows what the disguise costs.

Offensive words: a fixed list (LEXICON below), the same for every model. Candidates came from the OSACT 2022
training tweets (cleaned words of 3+ letters seen in 4+ tweets, at least 75% of them offensive; base rate 36%);
we kept by hand only insults, curses and vulgar words, and dropped topic words (e.g. "week", "photo", "halal").

  python src/offensive_catch.py "results/checkpoints/shared_osact5_*_full_seed1.pt"
  python src/offensive_catch.py "results/checkpoints/finetuned*_osact5_*_full_seed1.pt" --dataset osact4

Writes results/tables/offensive_catch.csv (running it again for a checkpoint replaces its rows).
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from DataHandling.DataLoaders import check_preprocessing, load_splits
from DataHandling.preprocess import normalise
from disguise import disguise
from explain import importances, join, marked_disguise
from models.base import BaseModel

TABLE = Path("results/tables/offensive_catch.csv")
USES = 0.10
LEXICON = set("""
كلب الكلب كلبه الكلبه كلاب يلعن ويلعن العن لعن لعنه يلعنهم يلعنكم لعنبو
قرف القرف هالقرف مقرف مقرفه يقرف يقرفهم مقزز مقززه
ديوث دياثه خرفان الخرفان يالخرفان خروف خرا الخرا الزق تبن
حيوان الحيوان حيوانات بهايم حمار حمير الحمير بقره البقره البقر التيس عنز العنز قرود تنبح
تفو تفوو تفله زباله الزباله قحبه القحبه شرموطه عاهره سحاقيه خنيث
غبي غبيه الغبي غباء وقح وقاحه الوقاحه والوقاحه
سكس نيك زبي طيز كسي كسم ممحون ممحونه ممحونات مشفوحات مشافيح
وسخه الوسخه وصخ وصخه اوسخ قذر قذره القذره معفن خايس بعر
قبيح فاشل فاشله فاشلين زفت الزفت رخيصه الرخص تافه تافهه التافهه سخيف
مصخره مسخره همج حقير متخلف متخلفه كذاب ياطحلب الطحالب انقلع
""".split())


def offensive(word: str) -> bool:
    return any(token in LEXICON for token in normalise(word).split())


def catch(path, dataset, tricks, share):
    model = BaseModel.load(path)
    check_preprocessing(model.cfg, path)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(path).stem
    test = load_splits(dataset)["test"]
    raw = test.loc[test["label"] == 1, "raw"].fillna("").astype(str).tolist()
    with_word = sum(any(offensive(w) for w in t.split()) for t in raw)
    print(f"{run} on {dataset}: {len(raw)} offensive test tweets, {with_word} with a listed offensive word")
    rows = []
    for trick in tricks:
        tweets = marked_disguise(raw, trick, share)
        assert [join(p, 1) for p in tweets] == disguise(raw, trick, share)[0]
        # only tweets with a disguised offensive word need scoring
        keep = [t for t, pieces in enumerate(tweets)
                if any(p[2] == "changed" and offensive(p[0]) for p in pieces)]
        scored = importances(model, [tweets[t] for t in keep])
        words = []
        for t, (p_clean, p_dis, units, clean, dis) in zip(keep, scored):
            pieces = tweets[t]
            for k, u in enumerate(units):
                if pieces[u][2] == "changed" and offensive(pieces[u][0]):
                    words.append((p_clean, p_dis, clean[k], dis[k], k == int(np.argmax(clean)),
                                  k == int(np.argmax(dis))))
        w = np.array(words, dtype=float).reshape(-1, 6)
        p_clean, p_dis, i_clean, i_dis, top_clean, top_dis = w.T
        row = {"run": run, "recipe": model.cfg.get("recipe"), "model": model.cfg["model"],
               "train_seed": model.cfg["seed"], "test_set": dataset, "trick": trick, "share": share,
               "offensive_tweets": len(raw), "tweets": len(keep), "words": len(w),
               "importance_clean": i_clean.mean(), "importance_disguised": i_dis.mean(),
               "top_clean": top_clean.mean(), "top_disguised": top_dis.mean(),
               "uses_clean": (i_clean >= USES).mean(), "uses_disguised": (i_dis >= USES).mean(),
               "flagged_clean": (p_clean >= 0.5).mean(), "flagged_disguised": (p_dis >= 0.5).mean(),
               "caught_clean": ((p_clean >= 0.5) & (i_clean >= USES)).mean(),
               "caught_disguised": ((p_dis >= 0.5) & (i_dis >= USES)).mean(),
               "flagged_by_other_words": ((p_dis >= 0.5) & (i_dis < USES)).mean(),
               # the case that matters most: the word carried the tweet (removing it alone drops P by >= 0.3)
               "carried_words": int((i_clean >= 0.3).sum()),
               "carried_still_flagged": (p_dis[i_clean >= 0.3] >= 0.5).mean() if (i_clean >= 0.3).any() else np.nan,
               "carried_p_clean": p_clean[i_clean >= 0.3].mean() if (i_clean >= 0.3).any() else np.nan,
               "carried_p_disguised": p_dis[i_clean >= 0.3].mean() if (i_clean >= 0.3).any() else np.nan}
        rows.append({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
        print(f"  {trick}: {len(w)} disguised offensive words in {len(keep)} tweets | caught "
              f"{row['caught_clean']:.0%} -> {row['caught_disguised']:.0%} | word used {row['uses_clean']:.0%} -> "
              f"{row['uses_disguised']:.0%} | tweet flagged {row['flagged_clean']:.0%} -> {row['flagged_disguised']:.0%} | word carried the tweet: "
              f"{row['carried_words']} words, still flagged {row['carried_still_flagged']:.0%}, "
              f"P {row['carried_p_clean']:.2f} -> {row['carried_p_disguised']:.2f}")
    return rows


def save(rows):
    new = pd.DataFrame(rows)
    if TABLE.exists():
        old = pd.read_csv(TABLE)
        done = set(zip(new["run"], new["test_set"]))
        old = old[[(r, d) not in done for r, d in zip(old["run"], old["test_set"])]]
        new = pd.concat([old, new], ignore_index=True)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(TABLE, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="checkpoint paths or glob patterns")
    parser.add_argument("--dataset", default="osact5")
    parser.add_argument("--tricks", nargs="+", default=["lookalike", "symbol", "space", "digit", "swap"])
    parser.add_argument("--share", type=float, default=0.5)
    args = parser.parse_args()
    paths = sorted({p for pattern in args.checkpoints for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit("no checkpoints match")
    for path in paths:
        save(catch(path, args.dataset, args.tricks, args.share))
    print(f"-> {TABLE}")


if __name__ == "__main__":
    main()
