"""Spelling tricks that people use to hide words from filters. Used by robustness.py (testing) and finetune.py (training).

Each trick makes ONE small change to a word. As in Pruthi et al. 2019, the first and last letters never change.
The tricks are applied to the RAW tweet, before normalise(),
because that is what a real system would receive.

  lookalike   swap a letter for one with the same shape but different dots   كلب -> كلت
  symbol      put a dot inside the word                                      كلب -> ك.لب
  digit       write a letter as a number (Arabizi style)                     حمار -> 7مار
  swap        swap two neighbouring letters                                  حمار -> حامر
  space       put a space inside the word                                    كلب -> ك لب
  tatweel     stretch the word with ـ (sanity check: normalise() undoes it)   كلب -> كـلب

Fine-tuning uses only TRAIN_TRICKS. digit and swap stay unseen, so the test can show whether a model learned
to handle disguised words in general or only the tricks it was trained on.

Try it:  python src/disguise.py
"""
import random
import re

_WORD = re.compile(r"[\u0621-\u063A\u0641-\u064A]{3,}")  # Arabic words of 3+ letters
_SKIP = re.compile(r"(https?://\S+|www\.\S+|@\w+)")      # links and mentions stay as they are
_MARKS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")  # diacritics and tatweel (normalise() removes them too)

LOOKALIKE = {"ب": "ت", "ت": "ث", "ث": "ت", "ج": "ح", "ح": "خ", "خ": "ح", "د": "ذ", "ذ": "د", "ر": "ز",
             "ز": "ر", "س": "ش", "ش": "س", "ص": "ض", "ض": "ص", "ط": "ظ", "ظ": "ط", "ع": "غ", "غ": "ع",
             "ف": "ق", "ق": "ف"}
DIGIT = {"ع": "3", "ح": "7", "خ": "5", "ط": "6", "ص": "9", "ق": "8", "ء": "2", "أ": "2"}


"""Replace one middle letter that is in the table; r in [0, 1) picks which one. None if there is none."""
def _replace_one(word, table, r):
    places = [i for i in range(1, len(word) - 1) if word[i] in table]
    if not places:
        return None
    i = places[int(r * len(places))]
    return word[:i] + table[word[i]] + word[i + 1:]


def _insert(word, text, r):
    i = 1 + int(r * (len(word) - 1))  # always inside the word
    return word[:i] + text + word[i:]


def _swap(word, r):
    places = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]]  # both letters in the middle
    if not places:
        return None
    i = places[int(r * len(places))]
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


TRICKS = {
    "lookalike": lambda word, r: _replace_one(word, LOOKALIKE, r),
    "symbol": lambda word, r: _insert(word, ".", r),
    "digit": lambda word, r: _replace_one(word, DIGIT, r),
    "swap": _swap,
    "space": lambda word, r: _insert(word, " ", r),
    "tatweel": lambda word, r: _insert(word, "\u0640", r),
}


TRAIN_TRICKS = ["lookalike", "symbol", "space"]  # letter replacement and splitting: the most common types on Facebook
TRAIN_SHARES = [0.2, 0.5]                        # the same amounts as in the test
TEST_SEED = 1                                    # robustness.py; the training seeds must be different
TRAIN_SEEDS = {"train": 101, "val": 102}         # finetune.py (OSACT 2020 train and val)


"""Apply one trick to about `share` of the Arabic words in every tweet.
Same tweets + trick + seed -> same output, so every model is tested on identical text. The words
changed at share 0.2 are also changed at share 0.5. Returns (tweets, share of words really changed):
it is lower than `share` when some words have no letter the trick can use (mainly `digit`).
"""
def disguise(tweets, trick, share, seed=TEST_SEED):
    rng = random.Random(f"{seed}-{trick}")
    total = changed = 0

    def change(match):
        nonlocal total, changed
        total += 1
        pick, r = rng.random(), rng.random()  # always draw both, so a higher share only adds words
        new = TRICKS[trick](match.group(), r) if pick < share else None
        if new is None:
            return match.group()
        changed += 1
        return new

    out = []
    for tweet in tweets:
        parts = _SKIP.split(_MARKS.sub("", tweet))
        out.append("".join(p if _SKIP.fullmatch(p) else _WORD.sub(change, p) for p in parts))
    return out, changed / max(1, total)


"""One disguised copy of every tweet of a "train" or "val" split: each tweet gets one of the TRAIN_TRICKS at one of the
TRAIN_SHARES, picked at random. Offensive and normal tweets are treated the same, otherwise a model could learn
that strange spelling means offensive. Same input -> same output, so every model is fine-tuned on identical text.
"""
def disguise_for_training(tweets, split):
    seed = TRAIN_SEEDS[split]
    copies = [disguise(tweets, trick, share, seed)[0] for trick in TRAIN_TRICKS for share in TRAIN_SHARES]
    rng = random.Random(f"{seed}-pick")
    return [copies[int(rng.random() * len(copies))][i] for i in range(len(tweets))]


if __name__ == "__main__":
    from DataHandling.preprocess import normalise
    tweet = "@USER يا حمار انت واحد غبي وحقير 😂 https://t.co/x"
    print("original".ljust(10), tweet)
    for name in TRICKS:
        new = disguise([tweet], name, 1.0)[0][0]
        print(name.ljust(10), new, "  -> model sees:", normalise(new))
