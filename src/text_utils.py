import re
import unicodedata

SPACE_PATTERN = re.compile(r"\s+")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")


def clean_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = URL_PATTERN.sub(" URL ", text)

    return SPACE_PATTERN.sub(" ", text).strip()


def word_count(text):
    return len(text.split())
