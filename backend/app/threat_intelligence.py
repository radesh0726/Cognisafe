"""Threat-intelligence layer (Phase 10).

Checks a URL against Google Safe Browsing, PhishTank and URLhaus and returns
one IntelEvidence per source.

status values:
  completed  - the service answered
  unavailable - no key configured, or the service could not be reached
  failed     - the service answered with an error or something unreadable

Privacy rule: only the URL (without query string or fragment) is sent to
external services. Message text is never sent.
"""
import base64
import json
import urllib.error
import urllib.parse
import urllib.request

from .config import settings
from .risk_engine import IntelEvidence

TIMEOUT_SECONDS = 5
FORM_HEADER = {"Content-Type": "application/x-www-form-urlencoded"}
NOT_PROOF = "This does not prove the link is safe."


def _without_query(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _post(endpoint: str, data: bytes, headers: dict) -> dict:
    request = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def _not_configured(source: str, key_name: str) -> IntelEvidence:
    return IntelEvidence(
        source=source,
        status="unavailable",
        detail=f"Not configured: no {key_name} set in .env.",
    )


def _check_google(url: str) -> IntelEvidence:
    key = settings.google_safe_browsing_api_key
    if not key:
        return _not_configured("google_safe_browsing", "GOOGLE_SAFE_BROWSING_API_KEY")

    body = {
        "client": {"clientId": "cognisafe", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": [
                "MALWARE",
                "SOCIAL_ENGINEERING",
                "UNWANTED_SOFTWARE",
                "POTENTIALLY_HARMFUL_APPLICATION",
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    endpoint = (
        "https://safebrowsing.googleapis.com/v4/threatMatches:find?key="
        + urllib.parse.quote(key)
    )
    reply = _post(endpoint, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})

    matches = reply.get("matches", [])
    if matches:
        kinds = sorted({m.get("threatType", "UNKNOWN") for m in matches})
        return IntelEvidence(
            source="google_safe_browsing",
            status="completed",
            listed_malicious=True,
            detail="Listed by Google Safe Browsing: " + ", ".join(kinds),
        )
    return IntelEvidence(
        source="google_safe_browsing",
        status="completed",
        listed_malicious=False,
        detail="Not found in Google Safe Browsing lists. " + NOT_PROOF,
    )


def _check_urlhaus(url: str) -> IntelEvidence:
    key = settings.urlhaus_auth_key
    if not key:
        return _not_configured("urlhaus", "URLHAUS_AUTH_KEY")

    data = urllib.parse.urlencode({"url": url}).encode("utf-8")
    reply = _post("https://urlhaus-api.abuse.ch/v1/url/", data, {**FORM_HEADER, "Auth-Key": key})

    query_status = reply.get("query_status")
    if query_status == "ok":
        return IntelEvidence(
            source="urlhaus",
            status="completed",
            listed_malicious=True,
            detail="Listed in URLhaus as a malware-distribution link.",
        )
    if query_status == "no_results":
        return IntelEvidence(
            source="urlhaus",
            status="completed",
            listed_malicious=False,
            detail="Not found in URLhaus. " + NOT_PROOF,
        )
    return IntelEvidence(source="urlhaus", status="failed", detail="Unexpected answer from URLhaus.")


def _check_phishtank(url: str) -> IntelEvidence:
    key = settings.phishtank_api_key
    if not key:
        return _not_configured("phishtank", "PHISHTANK_API_KEY")

    data = urllib.parse.urlencode(
        {
            "url": base64.b64encode(url.encode("utf-8")).decode("ascii"),
            "format": "json",
            "app_key": key,
        }
    ).encode("utf-8")
    reply = _post(
        "https://checkurl.phishtank.com/checkurl/",
        data,
        {**FORM_HEADER, "User-Agent": "phishtank/cognisafe"},
    )

    results = reply.get("results", {})
    if results.get("in_database") and results.get("valid"):
        return IntelEvidence(
            source="phishtank",
            status="completed",
            listed_malicious=True,
            detail="Listed in PhishTank as a verified phishing link.",
        )
    return IntelEvidence(
        source="phishtank",
        status="completed",
        listed_malicious=False,
        detail="Not confirmed as phishing in PhishTank. " + NOT_PROOF,
    )


def _safe_call(source: str, check, url: str) -> IntelEvidence:
    """Run one check; turn any network problem into an honest status."""
    try:
        return check(url)
    except urllib.error.HTTPError as error:
        return IntelEvidence(source=source, status="failed", detail=f"Service returned HTTP {error.code}.")
    except (urllib.error.URLError, OSError):
        return IntelEvidence(source=source, status="unavailable", detail="Could not reach the service.")
    except ValueError:
        return IntelEvidence(source=source, status="failed", detail="Unreadable reply from the service.")


def check_url(url: str) -> list[IntelEvidence]:
    clean = _without_query(url)
    return [
        _safe_call("google_safe_browsing", _check_google, clean),
        _safe_call("phishtank", _check_phishtank, clean),
        _safe_call("urlhaus", _check_urlhaus, clean),
    ]