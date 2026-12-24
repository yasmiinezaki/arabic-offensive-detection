import argparse
import random
import re
import time
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from DataHandling.DataLoaders import load_splits
from DataHandling.preprocess import light_normalise
from disguise import SKIP, TRAIN_SEEDS, TRAIN_TRICKS, TRICKS
from utils import get_device, load_config, save_run, set_seed

# Word recogniser that repairs disguised words before the classifier sees them (Pruthi et al. 2019):
#   disguised tweet -> recogniser -> repaired tweet -> normalise() -> classifier (not retrained)
# `space` is not trained on: it turns one word into two, which a word-by-word recogniser cannot join again.
# When it predicts <unk>, the backoff decides:
#   pass        keep the word as it is
#   dictionary  a word that is already real (after removing dots) is kept; otherwise look in the AraVec dictionary
#               for a real word with one letter with other dots, or the same letters in another order
#               (the most frequent one wins); if there is none, keep the word
#   rules       no model at all: every word goes straight to the dictionary step above. The baseline that shows
#               what the simple rules alone do, so the model only gets credit for what it adds
# The dictionary is the top `dictionary_size` AraVec words (outside data, not tied to any test set),
# saved with the recogniser. With keep_real, words in it are left as they are, so real words are never "repaired".
RECOGNIZER_TRICKS = []
for _trick in TRAIN_TRICKS:
    if _trick != "space":
        RECOGNIZER_TRICKS.append(_trick)

UNK_ID = 0       # output class of every word outside the vocabulary
IGNORE = -100    # padding positions, skipped by the loss
BACKOFFS = ["pass", "dictionary", "rules"]

# Letters with the same shape that differ only in their dots (Arabic spelling, not taken from the tricks)
SAME_SHAPE = ["بتثني", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق"]
# letter -> the other letters of its group, e.g. "ب" -> "تثني"
OTHER_DOTS = {}
for _group in SAME_SHAPE:
    for _letter in _group:
        OTHER_DOTS[_letter] = _group.replace(_letter, "")

# The Arabic letters ء..غ and ف..ي
LETTERS = []
for _code in [*range(0x0621, 0x063B), *range(0x0641, 0x064B)]:
    LETTERS.append(chr(_code))
# character -> id, starting at 1 (0 = any other character)
CHARS = {}
for _i, _char in enumerate(LETTERS + list("0123456789."), start=1):
    CHARS[_char] = _i

# A word: Arabic letters, possibly with the digits and dots that the tricks put in
_TOKEN = re.compile(r"[\u0621-\u063A\u0641-\u064A0-9.]+")
# At least one Arabic letter (a token of only digits or dots is not a word)
_ARABIC = re.compile(r"[\u0621-\u063A\u0641-\u064A]")
# Only Arabic letters (for the dictionary: no punctuation, digits or dots)
_ARABIC_WORD = re.compile(r"[\u0621-\u063A\u0641-\u064A]+")


# Split a tweet into parts and remember which parts are words: returns (parts, positions of the words).
# "".join(parts) gives the tweet back, so a repaired word can be put in its place.
# Every chunk gets light_normalise() (the safe part of normalise(): letter forms, digits inside words), so the
# vocabulary is not spent on spelling variants; dots at the start or end of a word are punctuation,
# dots inside it are left to the model.
def split_words(tweet):
    parts, places = [], []
    # cut the tweet around links and mentions
    for chunk in SKIP.split(tweet):
        # a link or a mention is kept as one part, it is never a word
        if SKIP.fullmatch(chunk):
            parts.append(chunk)
            continue
        chunk = light_normalise(chunk)
        end = 0  # where the previous word ended in the chunk
        for match in _TOKEN.finditer(chunk):
            word = match.group().strip(".")
            # only digits or dots, no Arabic letter: not a word
            if not _ARABIC.search(word):
                continue
            # where the word starts once its leading dots are removed
            start = match.start() + match.group().index(word)
            parts.append(chunk[end:start])   # the text between the previous word and this one
            places.append(len(parts))
            parts.append(word)
            end = start + len(word)
        parts.append(chunk[end:])
    return parts, places


# The words of a tweet, without the text between them
def words_of(tweet):
    parts, places = split_words(tweet)
    words = []
    for p in places:
        words.append(parts[p])
    return words


# Semi-character vector of a word: [first letter one-hot, last letter one-hot, counts of the middle letters]
def word_vector(word):
    size = len(CHARS) + 1
    # three blocks of `size` numbers: first letter, last letter, middle letters
    vector = torch.zeros(3 * size)
    vector[CHARS.get(word[0], 0)] = 1
    vector[size + CHARS.get(word[-1], 0)] = 1
    # the middle letters are only counted, their order is lost
    for letter in word[1:-1]:
        vector[2 * size + CHARS.get(letter, 0)] += 1
    return vector


# A BiLSTM over the word vectors of a tweet that predicts the intended word at every position
class ScRNNNet(nn.Module):
    def __init__(self, input_size, hidden, classes):
        super().__init__()
        self.bilstm = nn.LSTM(input_size, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, classes)

    def forward(self, x, lengths):                          # x: [batch, words, 3*chars]
        # packing skips the padding words of the shorter tweets
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.bilstm(packed)[0], batch_first=True)
        return self.out(h)                                  # [batch, words, classes]


# The trained recogniser: its settings, network and vocabulary, saved and loaded as one object
class Recognizer:

    def __init__(self, cfg):
        self.cfg = cfg
        self.net = None
        self.words = []  # class id -> word
        self.device = get_device()

    # The vocabulary is the vocab_size most frequent training words; every other word is <unk>
    def build(self, sentences):
        # how often every word appears in the training tweets
        counts = Counter()
        for sentence in sentences:
            for word in sentence:
                counts[word] += 1
        # class 0 is <unk>, then the most frequent words
        self.words = ["<unk>"]
        for word, _ in counts.most_common(self.cfg["vocab_size"]):
            self.words.append(word)
        # word -> class id
        self.ids = {}
        for i, word in enumerate(self.words):
            self.ids[word] = i
        self.net = ScRNNNet(3 * (len(CHARS) + 1), self.cfg["hidden_size"], len(self.words)).to(self.device)

    # Word vectors of every sentence, padded to the longest one, and the real lengths
    def encode(self, sentences):
        vectors = []
        lengths = []
        for sentence in sentences:
            # one row per word: [words, 3*chars]
            rows = []
            for word in sentence:
                rows.append(word_vector(word))
            vectors.append(torch.stack(rows))
            lengths.append(len(sentence))
        x = pad_sequence(vectors, batch_first=True)
        return x.to(self.device), torch.tensor(lengths)

    # Disguise about `corrupt_share` of the words (of 3+ letters) with one of the RECOGNIZER_TRICKS;
    # the targets stay the clean words
    def corrupt(self, sentences, rng):
        out = []
        for sentence in sentences:
            new = []
            for word in sentence:
                disguised = None
                # short words are never disguised (rng.random() is only drawn for words of 3+ letters)
                if len(word) >= 3 and rng.random() < self.cfg["corrupt_share"]:
                    disguised = TRICKS[rng.choice(RECOGNIZER_TRICKS)](word, rng.random())
                # a trick that could not change the word gives None, then the word stays as it is
                if disguised:
                    new.append(disguised)
                else:
                    new.append(word)
            out.append(new)
        return out

    # (inputs, lengths, target ids) batch by batch; padding positions get IGNORE as target
    def batches(self, inputs, targets):
        size = self.cfg["batch_size"]
        # i = first sentence of the batch
        for i in range(0, len(inputs), size):
            x, lengths = self.encode(inputs[i:i + size])
            # class id of every clean word, UNK_ID for words outside the vocabulary
            target_ids = []
            for sentence in targets[i:i + size]:
                ids = []
                for word in sentence:
                    ids.append(self.ids.get(word, UNK_ID))
                target_ids.append(torch.tensor(ids))
            y = pad_sequence(target_ids, batch_first=True, padding_value=IGNORE)
            yield x, lengths, y.to(self.device)

    # Share of words predicted wrongly (<unk> counts as correct for a word outside the vocabulary)
    def word_error_rate(self, inputs, targets):
        self.net.eval()
        wrong = total = 0
        with torch.no_grad():
            for x, lengths, y in self.batches(inputs, targets):
                # True for the real words, False for the padding
                real = y != IGNORE
                wrong += int((self.net(x, lengths).argmax(-1)[real] != y[real]).sum())
                total += int(real.sum())
        return wrong / max(1, total)

    # Train on new disguises every epoch, with early stopping on the val word error rate
    # (the val disguises are drawn once, so every epoch is scored on the same words)
    def fit(self, train, val):
        self.build(train)
        rng = random.Random(TRAIN_SEEDS["train"])
        val_inputs = self.corrupt(val, random.Random(TRAIN_SEEDS["val"]))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["learning_rate"])
        loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)

        best = float("inf")
        best_weights = None
        waited = 0
        log = []
        for epoch in range(1, self.cfg["epochs"] + 1):
            self.net.train()
            # shuffle the sentences every epoch
            order = list(range(len(train)))
            rng.shuffle(order)
            targets = []
            for i in order:
                targets.append(train[i])
            total = steps = 0
            for x, lengths, y in self.batches(self.corrupt(targets, rng), targets):
                optimizer.zero_grad()
                loss = loss_fn(self.net(x, lengths).flatten(0, 1), y.flatten())
                loss.backward()
                optimizer.step()
                total += loss.item()
                steps += 1

            error = self.word_error_rate(val_inputs, val)
            log.append({"epoch": epoch, "loss": round(total / steps, 4), "val_word_error": round(error, 4)})
            print(f"  epoch {epoch}: loss {total / steps:.4f}  val word error {error:.1%}")
            # a better epoch: keep a copy of its weights; otherwise stop after `patience` epochs without one
            if error < best:
                best = error
                waited = 0
                best_weights = {}
                for name, weights in self.net.state_dict().items():
                    best_weights[name] = weights.clone()
            else:
                waited += 1
                if waited >= self.cfg["patience"]:
                    break
        self.net.load_state_dict(best_weights)
        return log

    # The top `size` AraVec words (most frequent first), spelled as light_normalise() spells them
    def build_dictionary(self, path, size):
        from gensim.models import Word2Vec
        words = []
        seen = set()
        for word in Word2Vec.load(path, mmap="r").wv.index_to_key:
            word = light_normalise(word)
            # Arabic words of 2+ letters only, each one once (two AraVec words can become the same one)
            if len(word) >= 2 and _ARABIC_WORD.fullmatch(word) and word not in seen:
                seen.add(word)
                words.append(word)
        self.dictionary = words[:size]
        # forget the lookup tables of an earlier dictionary
        for old in ("_rank", "_by_letters"):
            self.__dict__.pop(old, None)

    # Lookup tables for the dictionary backoff, made once: word -> frequency rank, letters -> most frequent word
    def _dictionary_index(self):
        # a recogniser saved before the dictionary existed cannot use it
        if not getattr(self, "dictionary", None):
            raise ValueError("This recogniser has no dictionary: train it again with the current recognizer.py")
        if not hasattr(self, "_rank"):
            self._rank = {}
            for i, word in enumerate(self.dictionary):
                self._rank[word] = i
            # key = first letter, last letter, middle letters sorted; most frequent first, so setdefault keeps it
            self._by_letters = {}
            for word in self.dictionary:
                self._by_letters.setdefault((word[0], word[-1], "".join(sorted(word[1:-1]))), word)
        return self._rank, self._by_letters

    # A real word close to `word`: dots removed, one middle letter with other dots, or the same letters in another
    # order (first and last letters fixed). The most frequent candidate wins; None if there is none
    def from_dictionary(self, word):
        rank, by_letters = self._dictionary_index()
        word = word.replace(".", "")
        if len(word) < 2:
            return None
        # already a real word (perhaps after removing dots): keep it, not a more frequent neighbour
        if word in rank:
            return word
        candidates = []
        # one middle letter replaced by a letter of the same shape
        for i in range(1, len(word) - 1):
            for other in OTHER_DOTS.get(word[i], ""):
                candidates.append(word[:i] + other + word[i + 1:])
        # the same letters in another order
        candidates.append(by_letters.get((word[0], word[-1], "".join(sorted(word[1:-1])))))
        # the most frequent real candidate (lowest rank)
        best = None
        for candidate in candidates:
            if candidate in rank and (best is None or rank[candidate] < rank[best]):
                best = candidate
        return best

    # Repair every word of 3+ letters in every RAW tweet (call it before normalise()).
    # backoff: what happens to a word predicted as <unk> ("pass" or "dictionary", see the top of the file).
    # keep_real: words in the AraVec dictionary are left as they are
    def correct(self, tweets, backoff="pass", keep_real=False):
        if backoff == "dictionary" or keep_real:
            rank, _ = self._dictionary_index()
        self.net.eval()
        # (parts, places) of every tweet; the parts lists are changed in place below
        split = []
        for t in tweets:
            split.append(split_words(t))

        # rules only: no model, every word of 3+ letters goes to the dictionary (a real word is kept as it is)
        if backoff == "rules":
            out = []
            for parts, places in split:
                for place in places:
                    if len(parts[place]) >= 3:
                        found = self.from_dictionary(parts[place])
                        if found:
                            parts[place] = found
                out.append("".join(parts))
            return out

        # only tweets with at least one word go to the model
        todo = []
        for parts, places in split:
            if places:
                todo.append((parts, places))

        size = self.cfg["batch_size"]
        with torch.no_grad():
            for i in range(0, len(todo), size):
                batch = todo[i:i + size]
                # the words of every tweet of the batch
                sentences = []
                for parts, places in batch:
                    words = []
                    for p in places:
                        words.append(parts[p])
                    sentences.append(words)
                x, lengths = self.encode(sentences)
                predicted = self.net(x, lengths).argmax(-1).cpu().tolist()

                for (parts, places), ids in zip(batch, predicted):
                    for place, word_id in zip(places, ids):
                        # words shorter than 3 letters are never disguised, leave them
                        if len(parts[place]) < 3:
                            continue
                        # with keep_real a real AraVec word is trusted as it is
                        if keep_real and parts[place] in rank:
                            continue
                        # put the predicted word in its place, or use the backoff for <unk>
                        if word_id != UNK_ID:
                            parts[place] = self.words[word_id]
                        elif backoff == "dictionary":
                            found = self.from_dictionary(parts[place])
                            if found:
                                parts[place] = found

        # glue the parts of every tweet back together
        out = []
        for parts, _ in split:
            out.append("".join(parts))
        return out

    # save the whole object on the CPU, so it can be loaded on a machine without a GPU
    def save(self, path):
        self.net.to("cpu")
        self.device = "cpu"
        torch.save(self, path)

    # load a saved recogniser and move it to the GPU when there is one
    @staticmethod
    def load(path):
        model = torch.load(path, weights_only=False, map_location="cpu")
        model.device = get_device()
        model.net.to(model.device)
        return model


# The words of every raw tweet in a split (tweets without any Arabic word are left out)
def sentences_of(df):
    out = []
    for tweet in df["raw"].fillna("").astype(str):
        words = words_of(tweet)
        # skip tweets that have no Arabic word
        if words:
            out.append(words)
    return out


# The datasets the recogniser learns from: `train_datasets` in the config, or else only `dataset`
def training_datasets(cfg):
    return cfg.get("train_datasets") or [cfg["dataset"]]


# Name of the saved recogniser, e.g. recognizer_osact5_seed1 or recognizer_osact5_osact4_seed1
def recognizer_name(cfg):
    return f"recognizer_{'_'.join(training_datasets(cfg))}_seed{cfg['seed']}"


# Train the recogniser on the clean training tweets of one or more datasets (it never sees the labels)
#   python src/recognizer.py --config configs/recognizer.yaml
#   python src/recognizer.py --config configs/recognizer_more.yaml   (OSACT 2022 + OSACT 2020, bigger vocabulary)
def main():
    # import the class from the module, not from __main__, so robustness.py can load the saved file
    from recognizer import Recognizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config, {"seed": args.seed})
    set_seed(cfg["seed"])
    run_name = recognizer_name(cfg)
    print(f"Run: {run_name}")

    # the train and val tweets of every dataset it learns from, put together
    train = []
    val = []
    for name in training_datasets(cfg):
        splits = load_splits(name)
        train += sentences_of(splits["train"])
        val += sentences_of(splits["val"])
    print(f"  {len(train)} train and {len(val)} val tweets")

    model = Recognizer(cfg)
    start = time.time()
    epoch_log = model.fit(train, val)
    train_seconds = round(time.time() - start, 1)
    # the dictionary is not learned, it is read from AraVec after training
    model.build_dictionary(cfg["dictionary_path"], cfg["dictionary_size"])

    details = {"run": run_name, "config": cfg, "tricks": RECOGNIZER_TRICKS, "vocab_size": len(model.words),
               "dictionary_size": len(model.dictionary), "train_seconds": train_seconds, "epochs": epoch_log}
    save_run(run_name, details, model)
    print(f"  saved results/checkpoints/{run_name}.pt ({train_seconds} s)")


if __name__ == "__main__":
    main()
