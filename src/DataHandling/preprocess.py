import re
from functools import lru_cache
from pathlib import Path

# Diacritics rarely change which word it is in tweets, and AraVec was trained without them.
_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
# The stretching line used to lengthen words: جـــدا
_TATWEEL = "\u0640"
# Invisible characters: zero-width (non-)joiners, direction marks, emoji variation selector
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufe0e\ufe0f]")
# Web links
_URL = re.compile(r"https?://\S+|www\.\S+")
# User names: @ahmed
_MENTION = re.compile(r"@\w+")
# The same character 3 or more times in a row
_REPEAT = re.compile(r"(.)\1{2,}")
# Latin words and digits (Western, Arabic-Indic, Persian); @USER and URL are matched first so they survive
_LATIN_DIGITS = re.compile(r"@USER|URL|[A-Za-z0-9\u0660-\u0669\u06F0-\u06F9]+")
# Digits written instead of a letter (Arabizi): only between two Arabic letters, so real numbers are not touched.
# 2 stands for ء or أ; أ is far more common inside a word and becomes ا here.
_DIGIT_LETTERS = str.maketrans("2356789", "اعخطحقص")
_DIGIT_IN_WORD = re.compile(r"(?<=[\u0621-\u064A])[2356789](?=[\u0621-\u064A])")
# Arabic letters with dots between them: ك.لب
_DOTTED_WORD = re.compile(r"[\u0621-\u064A]+(?:\.+[\u0621-\u064A]+)+")
# The first of these that exists gives the list of real words (the unigram file is the one in configs/)
_ARAVEC = ["embeddings/aravec/full_uni_cbow_300_twitter.mdl", "embeddings/full_grams_cbow_300_twitter.mdl"]
# Placeholders that must not be removed
_KEEP = {"@USER", "URL"}
# Anything that is not a letter, a space or the @ of @USER: punctuation (، ؟ ! .) and emojis.
# Each one becomes its own token, so "غبي!!" -> "غبي ! !" and "حلو😂" -> "حلو 😂".
_SYMBOL = re.compile(r"([^\w\s@])")


# Write the letter back where a digit stands for it inside a word: وا7د -> واحد
def digits_to_letters(text: str) -> str:
    return _DIGIT_IN_WORD.sub(lambda m: m.group().translate(_DIGIT_LETTERS), text)


# Every single word AraVec knows. Loaded once, and only when a tweet has a dot inside a word.
@lru_cache(maxsize=None)
def aravec_words() -> frozenset:
    path = next((p for p in _ARAVEC if Path(p).exists()), None)
    if path is None:  # stop, or this computer would clean tweets differently from the others
        raise SystemExit(f"AraVec is needed to clean tweets: put it at {_ARAVEC[0]}")
    from gensim.models import Word2Vec
    print(f"  loading the AraVec word list from {path}")
    return frozenset(w for w in Word2Vec.load(path, mmap="r").wv.index_to_key if "_" not in w)


# Remove the dots inside a word if what is left is a word AraVec knows: ك.لب -> كلب
# Otherwise keep them, e.g. two words written as one: كده.عشان
def join_dotted(text: str) -> str:
    def join(match):
        word = match.group().replace(".", "")
        key = re.sub("[إأآ]", "ا", word).replace("ى", "ي").replace("ة", "ه")  # AraVec's spelling
        return word if key in aravec_words() else match.group()
    return _DOTTED_WORD.sub(join, text)


def normalise(text: str) -> str:
    """Clean one tweet. Emojis and punctuation are kept as separate tokens."""
    # Remove the OSACT line-break marker
    text = text.replace("<LF>", " ")            # OSACT line-break marker
    # Replace links with URL
    text = _URL.sub(" URL ", text)
    # Replace user names with @USER
    text = _MENTION.sub(" @USER ", text)
    # Remove diacritics and the stretching line
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    # Remove invisible characters
    text = _INVISIBLE.sub("", text)
    # Unify the alef forms
    text = re.sub("[إأآ]", "ا", text)
    # Unify final yaa and taa marbuta
    text = text.replace("ى", "ي").replace("ة", "ه")
    # Digits inside words back to letters (before the other digits are removed)
    text = digits_to_letters(text)
    # Remove dots inside known words (before punctuation is split off)
    text = join_dotted(text)
    # Cut long repeats down to 2, e.g. ههههه -> هه, !!!!! -> !!
    text = _REPEAT.sub(r"\1\1", text)
    # Remove English words and numbers, keep @USER and URL
    text = _LATIN_DIGITS.sub(lambda m: m.group() if m.group() in _KEEP else " ", text)
    # Open up hashtags: #بايع_الكليجا -> بايع الكليجا
    text = text.replace("_", " ").replace("#", " ")
    # Put spaces around punctuation and emojis
    text = _SYMBOL.sub(r" \1 ", text)
    # Collapse extra spaces
    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    for t in ["❤️❤️@TESTUSR في قلبي يااا مغلاك وبعينييي يا محلاك",
              "يا انت !! انت حلو , اسكت؟", "حلو😂😂😂 جدا.", "#بايع_الكليجا <LF> https://t.co/x"]:
        print(normalise(t).split())
