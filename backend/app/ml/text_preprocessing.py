"""Text cleaning shared by training and the live scanner.

Cleaning is deliberately light: punctuation and currency symbols are KEPT as
separate tokens because they carry scam signals ("!!!", "£1000", "%").
URLs, e-mail addresses and long numbers are replaced by placeholder tokens so
the model sees "a link was here" without memorising specific links or OTPs.

If you change anything here, bump PREPROCESS_VERSION and retrain: the
predictor refuses a model trained with a different version.
"""
import re
import unicodedata

PREPROCESS_VERSION = 1
MAX_CHARS = 3000

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_LONG_NUMBER_RE = re.compile(r"\d{4,}")
_SYMBOL_RE = re.compile(r"([£$€₹%!?])")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))[:MAX_CHARS]
    text = _URL_RE.sub(" urltoken ", text)
    text = _EMAIL_RE.sub(" emailtoken ", text)
    text = _LONG_NUMBER_RE.sub(" numtoken ", text)
    text = _SYMBOL_RE.sub(r" \1 ", text)
    return _SPACE_RE.sub(" ", text).strip().lower()