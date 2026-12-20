"""Step 4: Arabic tweet normalisation shared by all models."""
import re

#maybe this should change => does diacritics doesn't really change the word menaing?
_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
_TATWEEL = "\u0640"
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")
# Latin words and digits (Western, Arabic-Indic, Persian); @USER and URL are matched first so they survive
_LATIN_DIGITS = re.compile(r"@USER|URL|[A-Za-z0-9\u0660-\u0669\u06F0-\u06F9]+")
_KEEP = {"@USER", "URL"}


def normalise(text: str) -> str:
    """Clean one tweet. Emojis are kept as tokens."""
    text = _URL.sub(" URL ", text)
    text = _MENTION.sub(" @USER ", text)
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = _REPEAT.sub(r"\1\1", text)          # e.g. ههههه -> هه
    text = text.replace("<LF>", " ")            # OSACT line-break marker
    text = _LATIN_DIGITS.sub(lambda m: m.group() if m.group() in _KEEP else " ", text)
    text = text.replace("_", " ").replace("#", " ")  # #بايع_الكليجا -> بايع الكليجا
    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    print(normalise("❤️❤️@TESTUSR في قلبي يااا مغلاك وبعينييي يا محلاك"))
