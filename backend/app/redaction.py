"""Privacy helpers: remove sensitive data BEFORE anything is saved to the database."""
import re
from urllib.parse import urlsplit

_URL_RE = re.compile(r"https?://\S+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_DIGITS_RE = re.compile(r"\d{4,}")  # OTPs, card numbers, phone numbers

MAX_STORED_URL = 300
MAX_STORED_TEXT = 120


def redact_url(url: str) -> str:
    """Keep scheme, host and path. Drop credentials, query string and fragment."""
    parts = urlsplit(url)
    host = parts.netloc.rsplit("@", 1)[-1]  # removes user:password@
    result = f"{parts.scheme}://{host}{parts.path}"
    if parts.query:
        result += "?[redacted]"
    return result[:MAX_STORED_URL]


def redact_text(text: str) -> str:
    """Short preview of a message with links, emails and long numbers masked."""
    text = _URL_RE.sub(lambda m: redact_url(m.group(0)), text)
    text = _EMAIL_RE.sub("[email]", text)
    text = _DIGITS_RE.sub("[number]", text)
    text = " ".join(text.split())  # collapse whitespace/newlines
    if len(text) > MAX_STORED_TEXT:
        text = text[:MAX_STORED_TEXT] + "…"
    return text