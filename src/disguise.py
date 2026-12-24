import random
import re

# Spelling tricks people use to hide words from filters. Each one makes ONE small change to a word and,
# as in Pruthi et al. 2019, never changes the first and last letters. They are applied to the RAW tweet
# (before normalise()), because that is what a real system receives.
#   lookalike   letter with the same shape but other dots   كلب -> كلت
#   symbol      a dot inside the word                       كلب -> ك.لب
#   digit       a letter written as a number (Arabizi)      حمار -> 7مار
#   swap        two neighbouring letters swapped            حمار -> حامر
#   space       a space inside the word                     كلب -> ك لب
#   tatweel     stretched with ـ (normalise() undoes it)    كلب -> كـلب

# Arabic words of 3+ letters
_WORD = re.compile(r"[\u0621-\u063A\u0641-\u064A]{3,}")
# Links and mentions stay as they are
SKIP = re.compile(r"(https?://\S+|www\.\S+|@\w+)")
# Diacritics and tatweel (normalise() removes them too); recognizer.py uses SKIP and MARKS too
MARKS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")

LOOKALIKE = {"ب": "ت", "ت": "ث", "ث": "ت", "ج": "ح", "ح": "خ", "خ": "ح", "د": "ذ", "ذ": "د", "ر": "ز",
             "ز": "ر", "س": "ش", "ش": "س", "ص": "ض", "ض": "ص", "ط": "ظ", "ظ": "ط", "ع": "غ", "غ": "ع",
             "ف": "ق", "ق": "ف"}
DIGIT = {"ع": "3", "ح": "7", "خ": "5", "ط": "6", "ص": "9", "ق": "8", "ء": "2", "أ": "2"}


# Replace one middle letter that is in the table; r in [0, 1) picks which one. None if no letter can change
def _replace_one(word, table, r):
    # positions of the middle letters that the table can replace
    places = []
    for i in range(1, len(word) - 1):
        if word[i] in table:
            places.append(i)
    if not places:
        return None
    i = places[int(r * len(places))]
    return word[:i] + table[word[i]] + word[i + 1:]


# Put text somewhere inside the word (never before the first or after the last letter)
def _insert(word, text, r):
    i = 1 + int(r * (len(word) - 1))
    return word[:i] + text + word[i:]


# Swap two different neighbouring letters, both from the middle of the word
def _swap(word, r):
    # positions i where word[i] and word[i + 1] are different middle letters
    places = []
    for i in range(1, len(word) - 2):
        if word[i] != word[i + 1]:
            places.append(i)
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

# Fine-tuning only sees these tricks (letter replacement and splitting, the most common ones on Facebook),
# so digit and swap stay unseen and the test shows if a model learned disguised words in general
TRAIN_TRICKS = ["lookalike", "symbol", "space"]
TRAIN_SHARES = [0.2, 0.5]                        # the same amounts as in the test
TEST_SEED = 1                                    # robustness.py; the training seeds must be different
TRAIN_SEEDS = {"train": 101, "val": 102}         # finetune.py (OSACT 2020 train and val)


# Apply one trick to about `share` of the Arabic words of every tweet.
# Same tweets + trick + seed -> same output, so every model is tested on identical text. Two random numbers are drawn
# for every word whatever the share, so the words changed at share 0.2 are also changed at 0.5.
# Returns (tweets, share of words really changed): lower than `share` when a word has no letter the trick can use.
def disguise(tweets, trick, share, seed=TEST_SEED):
    rng = random.Random(f"{seed}-{trick}")
    total = changed = 0

    # called by re.sub for every Arabic word: returns the word to put in its place
    def change(match):
        nonlocal total, changed
        total += 1
        # pick decides if the word is changed, r decides where in the word
        pick, r = rng.random(), rng.random()
        new = None
        if pick < share:
            new = TRICKS[trick](match.group(), r)
        # the trick could not change this word, keep it
        if new is None:
            return match.group()
        changed += 1
        return new

    out = []
    for tweet in tweets:
        # cut the tweet around links and mentions so they are not changed
        parts = SKIP.split(MARKS.sub("", tweet))
        new_parts = []
        for part in parts:
            if SKIP.fullmatch(part):
                new_parts.append(part)
            else:
                new_parts.append(_WORD.sub(change, part))
        out.append("".join(new_parts))
    return out, changed / max(1, total)


# One disguised copy of every tweet of the "train" or "val" split: each tweet gets one of the TRAIN_TRICKS at one of
# the TRAIN_SHARES, picked at random. Offensive and normal tweets are treated the same, otherwise a model could
# learn that strange spelling means offensive.
def disguise_for_training(tweets, split):
    seed = TRAIN_SEEDS[split]
    # one full disguised copy of the tweets for every (trick, share) pair
    copies = []
    for trick in TRAIN_TRICKS:
        for share in TRAIN_SHARES:
            copies.append(disguise(tweets, trick, share, seed)[0])

    # for every tweet pick one of the copies at random
    rng = random.Random(f"{seed}-pick")
    out = []
    for i in range(len(tweets)):
        out.append(copies[int(rng.random() * len(copies))][i])
    return out


# Show every trick on one tweet:  python src/disguise.py
if __name__ == "__main__":
    from DataHandling.preprocess import normalise
    tweet = "@USER يا حمار انت واحد غبي وحقير 😂 https://t.co/x"
    print("original".ljust(10), tweet)
    for name in TRICKS:
        new = disguise([tweet], name, 1.0)[0][0]
        print(name.ljust(10), new, "  -> model sees:", normalise(new))
