"""A SMALL list of official sites. This is the only basis for a SAFE verdict.

SAFE is granted only for the HOMEPAGE of these sites: https, no port, no
credentials in the address, no path, no query. Deeper pages stay UNVERIFIED
because attackers abuse real sites (shared files, invoices, user content).

Extend this list carefully: only add domains whose front page you are sure of.
"""
from urllib.parse import urlsplit

from .ml.feature_extraction import parse_url_host

OFFICIAL_SITES = frozenset({
    "google.com", "youtube.com", "microsoft.com", "apple.com", "amazon.com",
    "paypal.com", "facebook.com", "instagram.com", "linkedin.com", "netflix.com",
    "wikipedia.org", "whatsapp.com",
})


def is_official_domain(url: str) -> bool:
    """Host is exactly an official domain or its 'www.' form (other subdomains don't count)."""
    hp = parse_url_host(url)
    if hp.is_ip:
        return False
    reg = hp.registered_domain
    return reg in OFFICIAL_SITES and hp.hostname in (reg, "www." + reg)


def is_official_homepage(url: str) -> bool:
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return False
    return (
        is_official_domain(url)
        and parts.scheme.lower() == "https"
        and parts.username is None and parts.password is None
        and port in (None, 443)
        and parts.path in ("", "/")
        and not parts.query and not parts.fragment
    )