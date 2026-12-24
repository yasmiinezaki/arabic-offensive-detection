"""Word recogniser that repairs disguised words before the classifier sees them (Pruthi et al. 2019, ACL).

disguised tweet -> recogniser -> repaired tweet -> normalise() -> classifier (unchanged, no retraining)

Each word is described by its first letter, its last letter and the counts of the letters in between (semi-character),
read by a BiLSTM over the whole tweet, which predicts the intended word. When it predicts <unk>, the backoff decides:
  pass        keep the word as it is
  neutral     replace it with a common word (NEUTRAL)
  dictionary  a word that is already real (after removing dots) is kept; otherwise look for a real word in the AraVec
              dictionary: one letter with other dots, or the same letters in another order; the most frequent one
              wins, otherwise keep the word
Before that, light_normalise() (the safe part of normalise()) unifies letter forms and turns digits inside words
into letters, so the vocabulary is not spent on spelling variants. Dots inside words are left to the model.

The dictionary is the top `dictionary_size` words of AraVec (outside data, not tied to any test set), stored in the
saved recogniser. With keep_real, words that are in it are left as they are, so real words are never "repaired".

Trained on the clean OSACT 2022 training tweets, disguising words with TRAIN_TRICKS only, so digit and swap stay
unseen. `space` is left out: it turns one word into two, which a word-by-word recogniser cannot join again.

Train:  python src/recognizer.py --config configs/recognizer.yaml
Test:   python src/robustness.py <checkpoints> --recognizer results/checkpoints/recognizer_osact5_seed1.pt
"""
import argparse
import json
import random
import re
import time
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from DataHandling.DataLoaders import load_splits
from DataHandling.fingerprint import check_data
from DataHandling.preprocess import light_normalise
from disguise import TRAIN_SEEDS, TRAIN_TRICKS, TRICKS
from run import RESULTS, load_config, set_seed

UNK_ID = 0       # output class of every word outside the vocabulary
IGNORE = -100    # padding positions, skipped by the loss
NEUTRAL = "في"
BACKOFFS = ["pass", "neutral", "dictionary"]
RECOGNIZER_TRICKS = [t for t in TRAIN_TRICKS if t != "space"]
# Letters with the same shape that differ only in their dots (Arabic spelling, not taken from the tricks)
SAME_SHAPE = ["بتثني", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق"]
OTHER_DOTS = {c: group.replace(c, "") for group in SAME_SHAPE for c in group}

LETTERS = [chr(c) for c in [*range(0x0621, 0x063B), *range(0x0641, 0x064B)]]
CHARS = {c: i for i, c in enumerate(LETTERS + list("0123456789."), start=1)}  # 0 = any other character

# A word: Arabic letters, possibly with the digits and dots that the tricks put in
_TOKEN = re.compile(r"[\u0621-\u063A\u0641-\u064A0-9.]+")
_SKIP = re.compile(r"(https?://\S+|www\.\S+|@\w+)")      # links and mentions stay as they are
_ARABIC = re.compile(r"[\u0621-\u063A\u0641-\u064A]")
_ARABIC_WORD = re.compile(r"[\u0621-\u063A\u0641-\u064A]+")


# Split a tweet into parts and mark which parts are words: (parts, positions of the words).
# Dots at the start or end of a word are punctuation, so they are not part of it.
def split_words(tweet):
    parts, places = [], []
    for chunk in _SKIP.split(tweet):
        if _SKIP.fullmatch(chunk):
            parts.append(chunk)
            continue
        chunk = light_normalise(chunk)  # the safe part of normalise(); dots inside words are left to the model
        end = 0
        for match in _TOKEN.finditer(chunk):
            word = match.group().strip(".")
            if not _ARABIC.search(word):
                continue
            start = match.start() + match.group().index(word)
            parts.append(chunk[end:start])
            places.append(len(parts))
            parts.append(word)
            end = start + len(word)
        parts.append(chunk[end:])
    return parts, places


# [first letter one-hot, last letter one-hot, counts of the middle letters]
def word_vector(word):
    size = len(CHARS) + 1
    vector = torch.zeros(3 * size)
    vector[CHARS.get(word[0], 0)] = 1
    vector[size + CHARS.get(word[-1], 0)] = 1
    for letter in word[1:-1]:
        vector[2 * size + CHARS.get(letter, 0)] += 1
    return vector


class ScRNNNet(nn.Module):
    def __init__(self, input_size, hidden, classes):
        super().__init__()
        self.bilstm = nn.LSTM(input_size, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, classes)

    def forward(self, x, lengths):                          # x: [batch, words, 3*chars]
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.bilstm(packed)[0], batch_first=True)
        return self.out(h)                                  # [batch, words, classes]


class Recognizer:

    def __init__(self, cfg):
        self.cfg = cfg
        self.net = None
        self.words = []  # class id -> word
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def build(self, sentences):
        counts = Counter(word for sentence in sentences for word in sentence)
        self.words = ["<unk>"] + [w for w, _ in counts.most_common(self.cfg["vocab_size"])]
        self.ids = {w: i for i, w in enumerate(self.words)}
        self.net = ScRNNNet(3 * (len(CHARS) + 1), self.cfg["hidden_size"], len(self.words)).to(self.device)

    def encode(self, sentences):
        x = pad_sequence([torch.stack([word_vector(w) for w in s]) for s in sentences], batch_first=True)
        return x.to(self.device), torch.tensor([len(s) for s in sentences])

    # Disguise about `corrupt_share` of the words; the targets stay the clean words.
    def corrupt(self, sentences, rng):
        out = []
        for sentence in sentences:
            new = []
            for word in sentence:
                disguised = None
                if len(word) >= 3 and rng.random() < self.cfg["corrupt_share"]:
                    disguised = TRICKS[rng.choice(RECOGNIZER_TRICKS)](word, rng.random())
                new.append(disguised or word)
            out.append(new)
        return out

    def batches(self, inputs, targets):
        size = self.cfg["batch_size"]
        for i in range(0, len(inputs), size):
            x, lengths = self.encode(inputs[i:i + size])
            y = pad_sequence([torch.tensor([self.ids.get(w, UNK_ID) for w in s]) for s in targets[i:i + size]],
                             batch_first=True, padding_value=IGNORE)
            yield x, lengths, y.to(self.device)

    # Share of words predicted wrongly (<unk> counts as correct for a word outside the vocabulary)
    def word_error_rate(self, inputs, targets):
        self.net.eval()
        wrong = total = 0
        with torch.no_grad():
            for x, lengths, y in self.batches(inputs, targets):
                real = y != IGNORE
                wrong += int((self.net(x, lengths).argmax(-1)[real] != y[real]).sum())
                total += int(real.sum())
        return wrong / max(1, total)

    def fit(self, train, val):
        self.build(train)
        rng = random.Random(TRAIN_SEEDS["train"])
        val_inputs = self.corrupt(val, random.Random(TRAIN_SEEDS["val"]))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["learning_rate"])
        loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)
        best, best_weights, waited, log = float("inf"), None, 0, []
        for epoch in range(1, self.cfg["epochs"] + 1):
            self.net.train()
            order = list(range(len(train)))
            rng.shuffle(order)
            targets = [train[i] for i in order]
            total = steps = 0
            for x, lengths, y in self.batches(self.corrupt(targets, rng), targets):  # new disguises every epoch
                optimizer.zero_grad()
                loss = loss_fn(self.net(x, lengths).flatten(0, 1), y.flatten())
                loss.backward()
                optimizer.step()
                total += loss.item()
                steps += 1
            error = self.word_error_rate(val_inputs, val)
            log.append({"epoch": epoch, "loss": round(total / steps, 4), "val_word_error": round(error, 4)})
            print(f"  epoch {epoch}: loss {total / steps:.4f}  val word error {error:.1%}")
            if error < best:
                best, waited = error, 0
                best_weights = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.cfg["patience"]:
                    break
        self.net.load_state_dict(best_weights)
        return log

    # The top `size` AraVec words (most frequent first), spelled as light_normalise() spells them
    def build_dictionary(self, path, size):
        from gensim.models import Word2Vec
        words = (light_normalise(w) for w in Word2Vec.load(path, mmap="r").wv.index_to_key)
        words = (w for w in words if len(w) >= 2 and _ARABIC_WORD.fullmatch(w))  # Arabic words only, no punctuation
        self.dictionary = list(dict.fromkeys(words))[:size]
        for old in ("_rank", "_by_letters"):  # lookup tables of an earlier dictionary
            self.__dict__.pop(old, None)

    # Lookup tables for the dictionary backoff: word -> frequency rank, letters -> most frequent word
    def _dictionary_index(self):
        if not getattr(self, "dictionary", None):
            raise ValueError("This recogniser has no dictionary: train it again with the current recognizer.py")
        if not hasattr(self, "_rank"):
            self._rank = {w: i for i, w in enumerate(self.dictionary)}
            self._by_letters = {}
            for w in self.dictionary:  # most frequent first, so setdefault keeps the most frequent word
                self._by_letters.setdefault((w[0], w[-1], "".join(sorted(w[1:-1]))), w)
        return self._rank, self._by_letters

    # A real word close to `word`: dots removed, one middle letter with other dots, or the same letters in another
    # order (first and last letters fixed). The most frequent candidate wins; None if there is none.
    def from_dictionary(self, word):
        rank, by_letters = self._dictionary_index()
        word = word.replace(".", "")
        if len(word) < 2:
            return None
        if word in rank:  # already a real word (perhaps after removing dots): keep it, not a more frequent neighbour
            return word
        candidates = []
        for i in range(1, len(word) - 1):
            candidates += [word[:i] + other + word[i + 1:] for other in OTHER_DOTS.get(word[i], "")]
        candidates.append(by_letters.get((word[0], word[-1], "".join(sorted(word[1:-1])))))
        found = [c for c in candidates if c in rank]
        return min(found, key=rank.get) if found else None

    # Repair every word of every RAW tweet (call this before normalise()).
    # keep_known: leave words that are already in the vocabulary as they are, and repair only the unknown ones.
    # keep_real: leave words that are in the AraVec dictionary as they are (real words are never "repaired").
    def correct(self, tweets, backoff="pass", keep_known=False, keep_real=False):
        if backoff not in BACKOFFS:
            raise ValueError(f"Unknown backoff '{backoff}'. Available: {BACKOFFS}")
        if backoff == "dictionary" or keep_real:
            rank, _ = self._dictionary_index()
        self.net.eval()
        split = [split_words(t) for t in tweets]
        todo = [(parts, places) for parts, places in split if places]
        size = self.cfg["batch_size"]
        with torch.no_grad():
            for i in range(0, len(todo), size):
                batch = todo[i:i + size]
                x, lengths = self.encode([[parts[p] for p in places] for parts, places in batch])
                predicted = self.net(x, lengths).argmax(-1).cpu().tolist()
                for (parts, places), ids in zip(batch, predicted):
                    for place, word_id in zip(places, ids):
                        if len(parts[place]) < 3:  # short words are never disguised
                            continue
                        if keep_known and parts[place] in self.ids:  # already a real word: trust it
                            continue
                        if keep_real and parts[place] in rank:      # a real AraVec word: trust it
                            continue
                        if word_id != UNK_ID:
                            parts[place] = self.words[word_id]
                        elif backoff == "neutral":
                            parts[place] = NEUTRAL
                        elif backoff == "dictionary":
                            parts[place] = self.from_dictionary(parts[place]) or parts[place]
        return ["".join(parts) for parts, _ in split]

    def save(self, path):
        self.net.to("cpu")
        self.device = "cpu"
        torch.save(self, path)

    @staticmethod
    def load(path):
        model = torch.load(path, weights_only=False, map_location="cpu")
        model.device = "cuda" if torch.cuda.is_available() else "cpu"
        model.net.to(model.device)
        return model


# The words of every raw tweet in a split
def sentences_of(df):
    out = []
    for tweet in df["raw"].fillna("").astype(str):
        parts, places = split_words(tweet)
        if places:
            out.append([parts[p] for p in places])
    return out


def main():
    # import from the module, not __main__, so that the saved file can be loaded by robustness.py
    from recognizer import Recognizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dataset")
    args = ap.parse_args()
    cfg = load_config(args.config, {"seed": args.seed, "dataset": args.dataset})
    set_seed(cfg["seed"])
    run_name = f"recognizer_{cfg['dataset']}_seed{cfg['seed']}"
    print(f"Run: {run_name}")

    data_fingerprints = check_data(cfg["dataset"])
    splits = load_splits(cfg["dataset"])
    model = Recognizer(cfg)
    start = time.time()
    epoch_log = model.fit(sentences_of(splits["train"]), sentences_of(splits["val"]))
    train_seconds = round(time.time() - start, 1)
    model.build_dictionary(cfg["dictionary_path"], cfg["dictionary_size"])

    for folder in ("runs", "checkpoints"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    details = {"run": run_name, "config": cfg, "tricks": RECOGNIZER_TRICKS, "vocab_size": len(model.words),
               "dictionary_size": len(model.dictionary),
               "data_fingerprints": data_fingerprints, "train_seconds": train_seconds, "epochs": epoch_log}
    with open(RESULTS / "runs" / f"{run_name}.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    model.save(RESULTS / "checkpoints" / f"{run_name}.pt")
    print(f"  saved results/checkpoints/{run_name}.pt ({train_seconds} s)")


if __name__ == "__main__":
    main()
