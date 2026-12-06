import json
import urllib.error

from app import threat_intelligence as ti
from app.config import settings


def clear_keys(monkeypatch):
    monkeypatch.setattr(settings, "google_safe_browsing_api_key", "")
    monkeypatch.setattr(settings, "phishtank_api_key", "")
    monkeypatch.setattr(settings, "urlhaus_auth_key", "")


def by_source(results):
    return {item.source: item for item in results}


def test_without_keys_every_source_is_unavailable(monkeypatch):
    clear_keys(monkeypatch)
    results = by_source(ti.check_url("https://example.com/"))
    assert set(results) == {"google_safe_browsing", "phishtank", "urlhaus"}
    for item in results.values():
        assert item.status == "unavailable"
        assert item.listed_malicious is False


def test_google_match_is_reported_as_malicious(monkeypatch):
    clear_keys(monkeypatch)
    monkeypatch.setattr(settings, "google_safe_browsing_api_key", "fake-test-key")
    monkeypatch.setattr(
        ti, "_post", lambda endpoint, data, headers: {"matches": [{"threatType": "MALWARE"}]}
    )
    google = by_source(ti.check_url("https://example.com/"))["google_safe_browsing"]
    assert google.status == "completed"
    assert google.listed_malicious is True
    assert "MALWARE" in google.detail


def test_not_listed_is_never_called_safe(monkeypatch):
    clear_keys(monkeypatch)
    monkeypatch.setattr(settings, "google_safe_browsing_api_key", "fake-test-key")
    monkeypatch.setattr(ti, "_post", lambda endpoint, data, headers: {})
    google = by_source(ti.check_url("https://example.com/"))["google_safe_browsing"]
    assert google.status == "completed"
    assert google.listed_malicious is False
    assert "does not prove" in google.detail


def test_network_failure_becomes_unavailable(monkeypatch):
    clear_keys(monkeypatch)
    monkeypatch.setattr(settings, "google_safe_browsing_api_key", "fake-test-key")

    def broken(endpoint, data, headers):
        raise urllib.error.URLError("no internet")

    monkeypatch.setattr(ti, "_post", broken)
    google = by_source(ti.check_url("https://example.com/"))["google_safe_browsing"]
    assert google.status == "unavailable"
    assert google.listed_malicious is False


def test_query_string_is_not_sent_to_google(monkeypatch):
    clear_keys(monkeypatch)
    monkeypatch.setattr(settings, "google_safe_browsing_api_key", "fake-test-key")
    sent = {}

    def capture(endpoint, data, headers):
        sent["body"] = data.decode("utf-8")
        return {}

    monkeypatch.setattr(ti, "_post", capture)
    ti.check_url("https://example.com/page?token=SECRET123#frag")
    body = json.loads(sent["body"])
    assert "SECRET123" not in sent["body"]
    assert body["threatInfo"]["threatEntries"][0]["url"] == "https://example.com/page"