"""SSRF guard: decides whether the SERVER may fetch a user-supplied URL.

Nothing in COGNISAFE fetches URLs yet. Any future fetcher (e.g. redirect
analysis) must call check_url_safe_to_fetch() for the first URL AND for every
redirect hop.

KNOWN LIMITATION: checking DNS here and fetching later lets an attacker change
the DNS answer in between ("DNS rebinding"). The real fetcher must connect to
the exact IP this check approved.
"""
import ipaddress
import socket
from urllib.parse import urlsplit

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {80, 443}


def _ip_is_public(ip_text: str) -> bool:
    ip = ipaddress.ip_address(ip_text.split("%", 1)[0])  # drop IPv6 zone id
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped                              # ::ffff:127.0.0.1 -> 127.0.0.1
    return ip.is_global and not ip.is_multicast


def check_url_safe_to_fetch(url: str) -> tuple[bool, str]:
    """Returns (True, "ok") or (False, reason)."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        port = parts.port
    except ValueError:
        return False, "Malformed URL"

    if parts.scheme not in ALLOWED_SCHEMES:
        return False, "Only http and https are allowed"
    if not host:
        return False, "URL has no host"
    if parts.username is not None or parts.password is not None:
        return False, "URLs with embedded credentials are not allowed"

    effective_port = port or (443 if parts.scheme == "https" else 80)
    if effective_port not in ALLOWED_PORTS:
        return False, "Port not allowed"

    # Resolve and check EVERY address. This also catches tricks like 2130706433
    # (decimal for 127.0.0.1), because the resolver turns them into real addresses.
    try:
        infos = socket.getaddrinfo(host, effective_port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return False, "Host could not be resolved"
    if not infos:
        return False, "Host could not be resolved"

    for info in infos:
        try:
            if not _ip_is_public(info[4][0]):
                return False, "Host resolves to a non-public address"
        except ValueError:
            return False, "Host resolved to an unrecognised address"

    return True, "ok"