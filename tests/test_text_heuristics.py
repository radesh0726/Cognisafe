import pytest

from app.risk_engine import EmbeddedLink
from app.schemas import Verdict
from app.text_heuristics import analyze_text, extract_urls


def ids(text, links=()):
    return {f.id for f in analyze_text(text, links).findings}


@pytest.mark.parametrize("text, expected", [
    ("Please share your OTP to verify your account", "otp_request"),
    ("Send me the PIN you just received", "otp_request"),
    ("Confirm your password and card number to continue", "credential_request"),
    ("Your account will be suspended. Act now!", "account_threat"),
    ("Your account will be suspended. Act now!", "urgency"),
    ("You have won a cash prize! Claim your prize", "reward_lottery"),
    ("Pay the processing fee to release your parcel", "payment_request"),
    ("Buy gift cards and send the codes", "risky_payment_method"),
    ("Install AnyDesk and tell me the code", "remote_access_request"),
    ("Do not tell anyone about this transfer", "secrecy_pressure"),
    ("Guaranteed returns, double your money in a week", "investment_guarantee"),
    ("Your parcel is on hold, reschedule delivery", "delivery_issue"),
])
def test_expected_rule_fires(text, expected):
    assert expected in ids(text)


@pytest.mark.parametrize("text", [
    "Your OTP is 482913. Do not share it with anyone.",
    "We will never ask you to share your OTP or PIN.",
    "Never share your password with anyone, not even our staff.",
    "Hey, are we still meeting for lunch tomorrow?",
])
def test_legitimate_wording_does_not_trigger_credential_rules(text):
    found = ids(text)
    assert "otp_request" not in found and "credential_request" not in found
    assert analyze_text(text).score == 0 or found <= {"urgency"}


def test_brand_link_mismatch_is_flagged():
    link = EmbeddedLink("http://paypal-verify.example.net/login", Verdict.UNVERIFIED, 20)
    assert "brand_link_mismatch" in ids("PayPal: your account is limited, log in at the link", [link])


def test_official_link_is_not_a_mismatch():
    link = EmbeddedLink("https://www.paypal.com/myaccount", Verdict.UNVERIFIED, 0)
    assert "brand_link_mismatch" not in ids("PayPal receipt: see your account", [link])


def test_flagged_and_shortened_links_add_findings():
    flagged = EmbeddedLink("http://bad.example/x", Verdict.SUSPICIOUS, 60)
    short = EmbeddedLink("https://bit.ly/abc", Verdict.UNVERIFIED, 20)
    found = ids("see this", [flagged, short])
    assert "link_flagged" in found and "link_shortener" in found


def test_score_is_capped_at_100():
    text = ("Share your OTP. Confirm your password. You have won a cash prize. "
            "Pay the processing fee. Install AnyDesk. Your account will be suspended. "
            "Do not tell anyone. Buy gift cards. Guaranteed returns.")
    assert analyze_text(text).score == 100


def test_extract_urls_handles_punctuation_www_duplicates_and_limit():
    text = "See www.example.com/page, and https://a.example/x). Also https://a.example/x"
    assert extract_urls(text) == ["https://www.example.com/page", "https://a.example/x"]
    many = " ".join(f"https://s{i}.example/" for i in range(8))
    assert len(extract_urls(many)) == 5