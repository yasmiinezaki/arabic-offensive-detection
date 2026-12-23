import numpy as np
from gensim.models import Word2Vec

PAD, UNK = "<pad>", "<unk>"
SPECIAL_TOKENS = [PAD, UNK]  # get ids 0 and 1

#Load AraVec (a gensim Word2Vec .mdl file) and return its word vectors.
def load_aravec(path: str):
    return Word2Vec.load(path).wv

#Map words to ids. A word gets an id if
#    - it is seen at least min_freq times in the training tweets, or
#    - it is seen at least once and AraVec has a vector for it, or
#    - it is one of the aravec_top_n most frequent AraVec words (so words that never
#    appear in a small training set, or only in another dialect, are not all <unk>).
#
def build_vocab(tweets, min_freq: int = 2, aravec=None, aravec_top_n: int = 0) -> dict:
    # count how often each word appears
    counts = {}
    for tweet in tweets:
        for word in tweet.split():
            counts[word] = counts.get(word, 0) + 1

    # keep frequent words, and rare words that AraVec knows
    words = []
    for word, count in counts.items():
        # check that the word has frequency more than the min freq
        is_frequent = count >= min_freq
        # check if the word is in AraVec
        is_in_aravec = aravec is not None and word in aravec
        # either frequent or in AraVec insert it 
        if is_frequent or is_in_aravec:
            words.append(word)

    # also add AraVec's most common words to our vocab
    if aravec is not None and aravec_top_n:
        seen = set(words)
        for word in aravec.index_to_key[:aravec_top_n]:
            if word not in seen:
                words.append(word)

    # Give each word an id
    # iterate on special tokens first
    vocab = {}
    for word in SPECIAL_TOKENS + words:
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


#Returns (matrix, oov_rate). Words missing from AraVec keep a small random vector.
#oov_rate = share of vocabulary words (excluding <pad>/<unk>) that AraVec does not know.
def embedding_matrix(vocab: dict, aravec, dim: int = 300, seed: int = 1):
    # one row per word, filled with small random numbers (same seed, same numbers)
    matrix = np.random.default_rng(seed).normal(0, 0.1, (len(vocab), dim)).astype("float32")
    matrix[vocab[PAD]] = 0.0

    # copy the AraVec vector of every word that AraVec knows
    total_words = 0
    known_words = 0
    for word, word_id in vocab.items():
        if word in SPECIAL_TOKENS:
            continue
        total_words += 1
        # assign every word in our vocab its corresponding embeding from aravec
        if word in aravec:
            matrix[word_id] = aravec[word]
            known_words += 1

    oov_rate = round(1 - known_words / max(1, total_words), 4)
    return matrix, oov_rate

# percentage of word tokens in these tweets that become <unk>.
def unk_rate(tweets, vocab: dict) -> float:
    total_tokens = 0
    unknown_tokens = 0
    for tweet in tweets:
        for word in tweet.split():
            total_tokens += 1
            if word not in vocab:
                unknown_tokens += 1
    return round(unknown_tokens / max(1, total_tokens), 4)


# Map each word in the tweet to its id (unseen words become <unk>), truncated to max_len.
# An empty tweet becomes a single <unk>.
def to_ids(tweet: str, vocab: dict, max_len: int) -> list:
    unk_id = vocab[UNK]
    ids = []
    for word in tweet.split()[:max_len]:
        word_id = vocab.get(word, unk_id)
        ids.append(word_id)

    if not ids:
        ids = [unk_id]
    return ids

# Pad every id list with <pad> up to the longest one in the batch.
def pad(batch: list, vocab: dict) -> list:
    # find the longest list
    max_width = 0
    # get the max tweet length in the batch
    for tweet in batch:
        max_width = max(max_width, len(tweet))

    padded_tweets = []
    # pad each tweet to max_width
    for tweet in batch:
        pad_length = max_width - len(tweet)
        padded_tweets.append(tweet + [vocab[PAD]] * pad_length)
    return padded_tweets

# Turn a list of tweets into equal-length lists of ids.
def encode(tweets: list, vocab: dict, max_len: int) -> list:
    batch_ids = []
    for tweet in tweets:
        batch_ids.append(to_ids(tweet, vocab, max_len))
    return pad(batch_ids, vocab)
