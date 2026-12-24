import re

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
# Placeholders that must not be removed
_KEEP = {"@USER", "URL"}
# Anything that is not a letter, a space or the @ of @USER: punctuation (، ؟ ! .) and emojis.
# Each one becomes its own token, so "غبي!!" -> "غبي ! !" and "حلو😂" -> "حلو 😂".
_SYMBOL = re.compile(r"([^\w\s@])")


# Write the letter back where a digit stands for it inside a word: وا7د -> واحد
def digits_to_letters(text: str) -> str:
    return _DIGIT_IN_WORD.sub(lambda m: m.group().translate(_DIGIT_LETTERS), text)


def light_normalise(text: str) -> str:
    """The safe part of normalise(): words stay whole and disguises stay visible (dots and spaces are kept).
    Used by the word recogniser, which must read a word before normalise() splits it at its dots."""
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
    # Cut long repeats down to 2, e.g. ههههه -> هه, !!!!! -> !!
    return _REPEAT.sub(r"\1\1", text)


def normalise(text: str) -> str:
    """Clean one tweet. Emojis and punctuation are kept as separate tokens."""
    # Remove the OSACT line-break marker
    text = text.replace("<LF>", " ")            # OSACT line-break marker
    # Replace links with URL
    text = _URL.sub(" URL ", text)
    # Replace user names with @USER
    text = _MENTION.sub(" @USER ", text)
    # Diacritics, invisible characters, letter forms, digits inside words, long repeats
    text = light_normalise(text)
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
