import pytest

from app.redaction import redact_text


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "url_model" in body["ml_models"]


def test_scan_url_clean_url_is_unverified_not_safe(client):
    r = client.post("/api/scan/url", json={"url": "https://example.com"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "UNVERIFIED"   # must never be SAFE without evidence
    assert body["risk_score"] == 0
    assert body["checks"]["local_heuristics"] == "completed"
    assert body["checks"]["ml_model"] == "unavailable"


@pytest.mark.parametrize(
    "bad",
   ["example.com", "ftp://example.com", "javascript:alert(1)", "https://exa mple.com", "http://", "http://example.com:abc/"],
)
def test_scan_url_rejects_invalid(client, bad):
    assert client.post("/api/scan/url", json={"url": bad}).status_code == 422


def test_scan_text_stub_is_unverified(client):
    r = client.post("/api/scan/text", json={"text": "Your OTP is 482913. Do not share."})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "UNVERIFIED"
    assert "482913" not in body["input"]     # OTP must be masked


def test_scan_text_rejects_blank(client):
    assert client.post("/api/scan/text", json={"text": "   "}).status_code == 422


def test_history_stores_redacted_url(client):
    client.post("/api/scan/url", json={"url": "https://user:pass@example.com/login?token=SECRET123#frag"})
    items = client.get("/api/history").json()["items"]
    assert items[0]["input"] == "https://example.com/login?[redacted]"


def test_history_filter_by_verdict(client):
    client.post("/api/scan/url", json={"url": "https://example.com"})
    assert client.get("/api/history?verdict=UNVERIFIED").json()["total"] == 1
    assert client.get("/api/history?verdict=MALICIOUS").json()["total"] == 0


def test_history_invalid_verdict_rejected(client):
    assert client.get("/api/history?verdict=BANANA").status_code == 422


def test_stats(client):
    client.post("/api/scan/url", json={"url": "https://example.com"})
    client.post("/api/scan/text", json={"text": "hello there"})
    body = client.get("/api/stats").json()
    assert body["total_scans"] == 2
    assert body["verdict_counts"]["UNVERIFIED"] == 2
    assert body["verdict_counts"]["MALICIOUS"] == 0


def test_redact_text_masks_numbers_and_emails():
    out = redact_text("Your OTP is 482913, mail me at a@b.com")
    assert out == "Your OTP is [number], mail me at [email]"