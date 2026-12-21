"""Step 4: Arabic tweet normalisation shared by all models."""
import re

# Diacritics rarely change which word it is in tweets, and AraVec was trained without them.
_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
_TATWEEL = "\u0640"
# Invisible characters: zero-width (non-)joiners, direction marks, emoji variation selector
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufe0e\ufe0f]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")
# Latin words and digits (Western, Arabic-Indic, Persian); @USER and URL are matched first so they survive
_LATIN_DIGITS = re.compile(r"@USER|URL|[A-Za-z0-9\u0660-\u0669\u06F0-\u06F9]+")
_KEEP = {"@USER", "URL"}
# Anything that is not a letter, a space or the @ of @USER: punctuation (، ؟ ! .) and emojis.
# Each one becomes its own token, so "غبي!!" -> "غبي ! !" and "حلو😂" -> "حلو 😂".
_SYMBOL = re.compile(r"([^\w\s@])")


def normalise(text: str) -> str:
    """Clean one tweet. Emojis and punctuation are kept as separate tokens."""
    text = text.replace("<LF>", " ")            # OSACT line-break marker
    text = _URL.sub(" URL ", text)
    text = _MENTION.sub(" @USER ", text)
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = _INVISIBLE.sub("", text)
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = _REPEAT.sub(r"\1\1", text)          # e.g. ههههه -> هه, !!!!! -> !!
    text = _LATIN_DIGITS.sub(lambda m: m.group() if m.group() in _KEEP else " ", text)
    text = text.replace("_", " ").replace("#", " ")  # #بايع_الكليجا -> بايع الكليجا
    text = _SYMBOL.sub(r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    for t in ["❤️❤️@TESTUSR في قلبي يااا مغلاك وبعينييي يا محلاك",
              "يا غبي!! انت حمار، اسكت؟", "حلو😂😂😂 جدا.", "#بايع_الكليجا <LF> https://t.co/x"]:
        print(normalise(t).split())
