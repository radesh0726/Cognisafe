"""URL feature extraction.

Used by BOTH training (Phase 4) and live inference, so a URL always turns into
exactly the same numbers in both places. Changing this file means the model
must be retrained.

extract_features() raises ValueError if the URL cannot be parsed.
"""
import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit

import tldextract

# Offline mode: use the public-suffix list bundled with the package, never download one.
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

SHORTENER_DOMAINS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "bit.do",
    "s.id", "t.ly", "lnkd.in", "fb.me", "youtu.be", "v.gd",
})

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "sign-in", "verify", "verification", "secure", "account",
    "update", "confirm", "password", "banking", "wallet", "billing", "suspend",
    "unlock", "recover", "webscr", "authenticate", "invoice", "payment",
)

# Matches hosts written as numbers: 3232235777, 0xC0A80101, 0x7f.0.0.1, 192.168.1.1
_NUMERIC_HOST_RE = re.compile(r"^(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){0,3}$")


@dataclass(frozen=True)
class HostParts:
    hostname: str
    is_ip: bool
    subdomain: str
    domain: str
    suffix: str

    @property
    def registered_domain(self) -> str:
        if self.is_ip:
            return self.hostname
        if self.domain and self.suffix:
            return f"{self.domain}.{self.suffix}"
        return self.domain or self.hostname

    @property
    def subdomain_labels(self) -> list[str]:
        return [label for label in self.subdomain.split(".") if label]


def _is_ip_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    return bool(_NUMERIC_HOST_RE.match(host))


def parse_url_host(url: str) -> HostParts:
    host = (urlsplit(url.strip()).hostname or "").lower()
    if _is_ip_host(host):
        return HostParts(hostname=host, is_ip=True, subdomain="", domain=host, suffix="")
    ext = _extract(host)
    return HostParts(
        hostname=host, is_ip=False,
        subdomain=ext.subdomain, domain=ext.domain, suffix=ext.suffix,
    )


def is_shortener_host(host: str) -> bool:
    return any(host == d or host.endswith("." + d) for d in SHORTENER_DOMAINS)


def shannon_entropy(text: str) -> float:
    """Randomness of a string in bits per character (0.0 = all the same character)."""
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "query_length",
    "num_dots", "num_subdomains", "num_hyphens_host", "num_hyphens_url",
    "num_digits", "digit_ratio", "host_digit_ratio", "num_special_chars",
    "has_ip_host", "is_https", "has_at_symbol", "num_suspicious_keywords",
    "is_shortener", "has_punycode", "has_non_ascii_host", "num_query_params",
    "path_depth", "has_nonstandard_port", "url_entropy", "host_entropy",
]

def canonical_host_url(url: str) -> str:
    """Reduce a URL to 'https://' + host name without 'www.'.

    The training data has shortcuts (legitimate rows are all bare
    'https://www.' homepages), so the model is only allowed to judge the
    domain. Path, query, port and '@' are left to the rule-based checks.
    """
    parts = urlsplit(url.strip())
    parts.port  # raises ValueError for an invalid port
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError("URL has no host name")
    if host.startswith("www."):
        host = host[4:]
    return "https://" + host

def extract_features(url: str) -> dict[str, float]:
    url = canonical_host_url(url)
    parts = urlsplit(url)          # may raise ValueError
    port = parts.port              # may raise ValueError
    hp = parse_url_host(url)
    host = hp.hostname
    lower = url.lower()
    n = max(len(url), 1)

    digits = sum(c.isdigit() for c in url)
    host_digits = sum(c.isdigit() for c in host)

    features = {
        "url_length": len(url),
        "hostname_length": len(host),
        "path_length": len(parts.path),
        "query_length": len(parts.query),
        "num_dots": url.count("."),
        "num_subdomains": len(hp.subdomain_labels),
        "num_hyphens_host": host.count("-"),
        "num_hyphens_url": url.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / n,
        "host_digit_ratio": host_digits / max(len(host), 1),
        "num_special_chars": sum(1 for c in url if not c.isalnum() and c not in "./:-"),
        "has_ip_host": int(hp.is_ip),
        "is_https": int(parts.scheme.lower() == "https"),
        "has_at_symbol": int("@" in url),
        "num_suspicious_keywords": sum(1 for k in SUSPICIOUS_KEYWORDS if k in lower),
        "is_shortener": int(is_shortener_host(host)),
        "has_punycode": int(any(label.startswith("xn--") for label in host.split("."))),
        "has_non_ascii_host": int(any(ord(c) > 127 for c in host)),
        "num_query_params": len(parse_qsl(parts.query, keep_blank_values=True)),
        "path_depth": len([s for s in parts.path.split("/") if s]),
        "has_nonstandard_port": int(port is not None and port not in (80, 443)),
        "url_entropy": shannon_entropy(url),
        "host_entropy": shannon_entropy(host),
    }
    # Fixed order, and a KeyError here would catch any mismatch with FEATURE_NAMES.
    return {name: float(features[name]) for name in FEATURE_NAMES}


def features_vector(url: str) -> list[float]:
    return list(extract_features(url).values())