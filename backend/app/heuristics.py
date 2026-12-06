"""Rule-based URL red-flag checks.

IMPORTANT: this is NOT machine learning. These are hand-written rules with
hand-set weights. The score is an ordinal indicator (higher = more red flags),
NOT a probability.
"""
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit

from .ml.feature_extraction import SUSPICIOUS_KEYWORDS, is_shortener_host, parse_url_host

# Starter list: brand -> its official registered domains. Extend as needed.
# Limitation: misses look-alikes such as "paypa1.com" and brands not listed here.
BRAND_DOMAINS: dict[str, set[str]] = {
    "paypal": {"paypal.com", "paypal.me"},
    "google": {"google.com", "google.co.in", "google.co.uk", "gmail.com", "youtube.com", "goo.gl"},
    "microsoft": {"microsoft.com", "live.com", "office.com", "outlook.com", "microsoftonline.com", "azure.com"},
    "apple": {"apple.com", "icloud.com"},
    "amazon": {"amazon.com", "amazon.in", "amazon.co.uk", "amazon.de", "amazon.ca",
               "amazon.com.au", "amazon.co.jp", "amazonaws.com"},
    "facebook": {"facebook.com", "fb.com", "fb.me"},
    "instagram": {"instagram.com"},
    "whatsapp": {"whatsapp.com", "whatsapp.net"},
    "netflix": {"netflix.com"},
    "linkedin": {"linkedin.com"},
    "dropbox": {"dropbox.com"},
    "sbi": {"sbi.co.in", "onlinesbi.sbi", "onlinesbi.com", "sbicard.com"},
    "hdfc": {"hdfcbank.com", "hdfc.com", "hdfclife.com"},
    "icici": {"icicibank.com", "icicidirect.com", "icicilombard.com", "iciciprulife.com"},
    "paytm": {"paytm.com"},
    "phonepe": {"phonepe.com"},
    "flipkart": {"flipkart.com"},
    "irctc": {"irctc.co.in"},
}

# Weak evidence only (these TLDs are cheap/free, so they are abused more often).
SUSPICIOUS_TLDS = frozenset(
    {"tk", "ml", "ga", "cf", "gq", "top", "click", "zip", "mov", "country", "kim", "loan"}
)

_CONFUSABLE_SCRIPTS = {"LATIN", "CYRILLIC", "GREEK"}


@dataclass(frozen=True)
class Finding:
    id: str
    severity: str   # "high" | "medium" | "low"
    points: int
    message: str


@dataclass(frozen=True)
class HeuristicResult:
    score: int                  # 0-100, capped sum of points
    findings: list[Finding]


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def _decode_label(label: str) -> str:
    if label.startswith("xn--"):
        try:
            return label[4:].encode("ascii").decode("punycode")
        except UnicodeError:
            return label
    return label


def _scripts(text: str) -> set[str]:
    scripts = set()
    for ch in text:
        if ch.isalpha():
            try:
                scripts.add(unicodedata.name(ch).split()[0])
            except ValueError:
                pass
    return scripts


def analyze_url(url: str) -> HeuristicResult:
    url = url.strip()
    parts = urlsplit(url)
    hp = parse_url_host(url)
    host = hp.hostname
    lower = url.lower()
    findings: list[Finding] = []

    def add(fid: str, severity: str, points: int, message: str) -> None:
        findings.append(Finding(fid, severity, points, message))

    if hp.is_ip:
        add("ip_host", "high", 30, "The link uses a raw IP address instead of a website name.")

    if "@" in parts.netloc:
        add("at_symbol", "high", 30,
            "The link contains an '@' sign, which can hide the real destination.")

    # Internationalised-domain tricks
    labels = host.split(".")
    has_puny = any(label.startswith("xn--") for label in labels)
    has_non_ascii = any(ord(c) > 127 for c in host)
    mixed = any(len(_scripts(_decode_label(l)) & _CONFUSABLE_SCRIPTS) > 1 for l in labels)
    if has_puny:
        add("punycode", "medium", 15,
            "The domain uses encoded (punycode) characters, which are sometimes used to imitate real sites.")
    if mixed:
        add("homograph_mixed_script", "high", 40,
            "The domain mixes letters from different alphabets (such as Latin and Cyrillic), a common look-alike trick.")
    elif has_non_ascii and not has_puny:
        add("non_ascii_domain", "medium", 15,
            "The domain contains non-English characters, which can be used to imitate real sites.")

    if is_shortener_host(host):
        add("shortener", "medium", 20, "This is a shortened link, so the real destination is hidden.")

    if len(hp.subdomain_labels) >= 3:
        add("excessive_subdomains", "medium", 15,
            "The address has many subdomain levels, a common way to make a fake site look official.")

    # Brand impersonation (a brand name appears, but the site is not the brand's own)
    host_tokens = _tokens(host)
    path_tokens = _tokens(parts.path)
    reg = hp.registered_domain
    host_brand = next(
        (b for b, legit in BRAND_DOMAINS.items() if b in host_tokens and reg not in legit), None
    )
    if host_brand:
        add("brand_impersonation", "high", 35,
            f"The address mentions '{host_brand}' but does not appear to be an official {host_brand} website.")
    else:
        path_brand = next(
            (b for b, legit in BRAND_DOMAINS.items() if b in path_tokens and reg not in legit), None
        )
        if path_brand:
            add("brand_in_path", "medium", 15,
                f"The link mentions '{path_brand}' in its path, but the site is not an official {path_brand} website.")

    found = [k for k in SUSPICIOUS_KEYWORDS if k in lower]
    if len(found) >= 2:
        add("suspicious_keywords", "medium", 15,
            f"The link contains several words often used in phishing ({', '.join(found[:3])}).")

    if not hp.is_ip and hp.suffix.split(".")[-1] in SUSPICIOUS_TLDS:
        add("suspicious_tld", "low", 8,
            "The domain ending is one that is frequently abused (weak warning sign on its own).")

    if host.count("-") >= 3:
        add("many_hyphens", "low", 8, "The domain name contains many hyphens.")

    if parts.scheme.lower() != "https":
        add("no_https", "low", 10, "The link does not use HTTPS, so the connection is not encrypted.")

    if parts.port not in (None, 80, 443):
        add("nonstandard_port", "low", 10, "The link uses an unusual network port.")

    if len(url) > 100:
        add("long_url", "low", 8, "The link is unusually long.")

    findings.sort(key=lambda f: (-f.points, f.id))
    score = min(100, sum(f.points for f in findings))
    return HeuristicResult(score=score, findings=findings)