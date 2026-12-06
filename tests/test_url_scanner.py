import math

import pytest

from app.heuristics import analyze_url
from app.ml.feature_extraction import (
    FEATURE_NAMES, extract_features, features_vector, shannon_entropy,
)
from app.scanner import scan_url
from app.schemas import Verdict


def ids(url: str) -> set[str]:
    return {f.id for f in analyze_url(url).findings}


def test_clean_url_has_no_findings():
    result = analyze_url("https://example.com/")
    assert result.score == 0
    assert result.findings == []


@pytest.mark.parametrize(
    "url, expected",
    [
        ("http://192.168.1.1/login", "ip_host"),
        ("http://3232235777/", "ip_host"),
        ("https://bit.ly/abc123", "shortener"),
        ("http://xn--pple-43d.com/", "punycode"),
        ("http://\u0430pple.com/", "homograph_mixed_script"),
        ("https://a.b.c.d.example.com/", "excessive_subdomains"),
        ("https://example.com:8443/", "nonstandard_port"),
        ("http://google.com@evil.example.org/", "at_symbol"),
        ("http://paypal-secure-login.com/", "brand_impersonation"),
        ("https://paypal.com.account-verify.example.net/", "brand_impersonation"),
        ("http://example.com/", "no_https"),
        ("https://secure-login-verify.example.com/account", "suspicious_keywords"),
        ("https://example.tk/", "suspicious_tld"),
        ("https://my-very-long-name-with-many-hyphens.example.com/", "many_hyphens"),
        ("https://example.com/paypal/login", "brand_in_path"),
    ],
)
def test_expected_finding_is_raised(url, expected):
    assert expected in ids(url)


def test_official_brand_domain_not_flagged():
    found = ids("https://www.paypal.com/signin")
    assert "brand_impersonation" not in found
    assert "brand_in_path" not in found


def test_strong_signals_give_suspicious():
    result = scan_url("http://paypal-secure-login.com/")
    assert result.verdict == Verdict.SUSPICIOUS
    assert result.risk_score >= 50


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/",
        "https://www.paypal.com/signin",
        "http://paypal-secure-login.com/",
        "https://www.python.org/",
    ],
)
def test_scanner_never_returns_safe(url):
    assert scan_url(url).verdict != Verdict.SAFE


def test_heuristics_alone_never_return_malicious():
    result = scan_url("http://\u0430pple.com@192.168.1.1:8080/paypal/login-verify-secure")
    assert result.verdict in (Verdict.SUSPICIOUS, Verdict.UNVERIFIED)


def test_scan_reports_which_layers_ran():
    result = scan_url("https://example.com/")
    assert result.checks["local_heuristics"] == "completed"
    assert result.checks["ml_model"] == "unavailable"


def test_api_returns_technical_details(client):
    body = client.post("/api/scan/url", json={"url": "http://paypal-secure-login.com/"}).json()
    assert body["verdict"] == "SUSPICIOUS"
    assert body["details"]["heuristics"]["score"] == body["risk_score"]


# ---- feature extraction ----

def test_feature_vector_matches_names():
    feats = extract_features("https://example.com/a/b?x=1&y=2")
    assert list(feats) == FEATURE_NAMES
    assert len(features_vector("https://example.com")) == len(FEATURE_NAMES)
    assert all(math.isfinite(v) for v in feats.values())


def test_feature_values():
    url = "https://example.com/a/b?x=1&y=2"
    f = extract_features(url)
    assert f["is_https"] == 1.0
    assert f["has_ip_host"] == 0.0
    assert f["num_query_params"] == 0.0
    assert f["path_depth"] == 0.0  # the path is removed before the model sees the URL
    assert f["url_length"] == float(len("https://example.com"))  # only the domain is measured
    assert f["is_shortener"] == 0.0


def test_ip_at_and_shortener_features():
    assert extract_features("http://8.8.8.8/")["has_ip_host"] == 1.0
    assert extract_features("http://a@b.example.com/")["has_at_symbol"] == 0.0
    assert extract_features("https://bit.ly/x")["is_shortener"] == 1.0


def test_entropy():
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("abcd") == pytest.approx(2.0)


def test_unparseable_url_raises_value_error():
    with pytest.raises(ValueError):
        extract_features("http://[bad/")