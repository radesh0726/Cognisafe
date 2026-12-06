from app.schemas import ScanResult, Verdict
from app.text_scanner import scan_text

SCAM = ("Dear customer, your bank account will be blocked today. "
        "Share your OTP now to verify: http://sbi-kyc.example.com")


def test_scam_message_is_suspicious_even_without_the_model():
    result = scan_text(SCAM)
    assert result.verdict == Verdict.SUSPICIOUS
    assert result.checks["local_heuristics"] == "completed"
    assert result.checks["ml_model"] == "unavailable"


def test_ordinary_message_is_unverified_never_safe():
    result = scan_text("Hey, are we still meeting for lunch tomorrow?")
    assert result.verdict == Verdict.UNVERIFIED and result.risk_score == 0


def test_genuine_otp_message_is_not_flagged():
    result = scan_text("Your OTP is 482913. Do not share it with anyone.")
    assert result.verdict == Verdict.UNVERIFIED
    assert "482913" not in result.input


def test_confirmed_malicious_link_makes_the_message_malicious(monkeypatch):
    def fake_scan(url):
        return ScanResult(verdict=Verdict.MALICIOUS, risk_score=95, input=url, reasons=["x"],
                          recommended_action="y", checks={})
    monkeypatch.setattr("app.text_scanner.scan_url", fake_scan)
    result = scan_text("Check this out http://evil.example/offer")
    assert result.verdict == Verdict.MALICIOUS
    assert result.details["rule"] == "embedded_link_malicious"


def test_embedded_links_are_stored_without_query_strings():
    result = scan_text("Open http://evil.example/p?token=SECRET123 now")
    assert result.details["embedded_links"][0]["url"] == "http://evil.example/p?[redacted]"
    assert "SECRET123" not in str(result.details)


def test_api_reports_rule_and_confidence(client):
    body = client.post("/api/scan/text", json={"text": SCAM}).json()
    assert body["verdict"] == "SUSPICIOUS"
    assert body["details"]["rule"] in ("rules_only", "ml_and_rules_agree")
    assert body["details"]["confidence"] in ("medium", "high")