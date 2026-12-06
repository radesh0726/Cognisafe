import itertools

import pytest

from app.heuristics import Finding
from app.official_sites import is_official_homepage
from app.risk_engine import (
    EmbeddedLink, HeuristicEvidence, IntelEvidence, MlEvidence, assess,
)
from app.scanner import scan_url
from app.schemas import Verdict


def heur(score=0):
    findings = (Finding("test_rule", "high", score, "A test warning sign."),) if score else ()
    return HeuristicEvidence("completed", score, findings)


def ml_flag(score):
    return MlEvidence("completed", True, "phishing", score, "m")


ML_OFF = MlEvidence("unavailable")
ML_FAILED = MlEvidence("failed")
ML_LEGIT = MlEvidence("completed", False, "legitimate", 0.05, "m")
HIT = IntelEvidence("google_safe_browsing", "completed", True)
HIT2 = IntelEvidence("urlhaus", "completed", True)
CLEAN = IntelEvidence("urlhaus", "completed", False)
FAILED = IntelEvidence("phishtank", "failed")


def run(kind="url", h=0, ml=ML_OFF, intel=(), embedded=(), homepage=False):
    return assess(kind=kind, heuristics=heur(h), ml=ml, intel=intel,
                  embedded=embedded, official_homepage=homepage)


def test_intel_listing_gives_malicious():
    a = run(intel=[HIT])
    assert a.verdict == Verdict.MALICIOUS and a.risk_score == 95 and a.confidence == "high"


def test_two_intel_listings_give_top_score():
    assert run(intel=[HIT, HIT2]).risk_score == 100


def test_intel_listing_wins_over_clean_sources_and_ml():
    a = run(ml=ML_LEGIT, intel=[HIT, CLEAN])
    assert a.verdict == Verdict.MALICIOUS
    assert any("Other sources did not list it" in r for r in a.reasons)


def test_ml_and_rules_without_confirmation_are_never_malicious():
    a = run(h=100, ml=ml_flag(0.999))
    assert a.verdict == Verdict.SUSPICIOUS
    assert a.risk_score <= 89


def test_ml_and_rules_agree_is_high_confidence():
    a = run(h=30, ml=ml_flag(0.6))
    assert a.verdict == Verdict.SUSPICIOUS and a.confidence == "high" and a.risk_score >= 70


def test_rules_only_is_medium_and_notes_disagreement():
    a = run(h=60, ml=ML_LEGIT)
    assert a.verdict == Verdict.SUSPICIOUS and a.confidence == "medium"
    assert any("did not flag it" in r for r in a.reasons)


def test_ml_alone_confidence_depends_on_score_band():
    assert run(ml=ml_flag(0.95)).confidence == "medium"
    low = run(ml=ml_flag(0.60))
    assert low.verdict == Verdict.SUSPICIOUS and low.confidence == "low"


def test_clean_intel_does_not_clear_an_ml_flag():
    assert run(ml=ml_flag(0.95), intel=[CLEAN]).verdict == Verdict.SUSPICIOUS


def test_nothing_found_is_unverified_not_safe():
    a = run()
    assert a.verdict == Verdict.UNVERIFIED and a.risk_score == 0


def test_all_layers_failing_is_unverified_and_says_so():
    a = assess(kind="url", heuristics=HeuristicEvidence("failed"), ml=ML_FAILED, intel=[FAILED])
    assert a.verdict == Verdict.UNVERIFIED
    assert any("could not be used" in r for r in a.reasons)
    assert a.checks["threat_intelligence"] == "failed"


def test_official_homepage_with_no_findings_is_safe():
    a = run(homepage=True)
    assert a.verdict == Verdict.SAFE and a.risk_score <= 10 and a.confidence == "medium"


def test_safe_confidence_is_high_when_ml_and_intel_ran():
    assert run(ml=ML_LEGIT, intel=[CLEAN], homepage=True).confidence == "high"


def test_ml_flag_on_official_homepage_is_a_conflict_not_safe():
    a = run(ml=ml_flag(0.7), homepage=True)
    assert a.verdict == Verdict.UNVERIFIED and a.rule == "conflict_verified_site_vs_ml"


def test_any_finding_blocks_safe():
    assert run(h=10, homepage=True).verdict != Verdict.SAFE


def test_messages_are_never_safe():
    assert run(kind="text", homepage=True).verdict != Verdict.SAFE


def test_malicious_link_inside_message_makes_message_malicious():
    link = EmbeddedLink("http://evil.example/x", Verdict.MALICIOUS, 95)
    a = run(kind="text", embedded=[link])
    assert a.verdict == Verdict.MALICIOUS and a.rule == "embedded_link_malicious"


def test_invariants_over_many_combinations():
    ml_options = [ML_OFF, ML_FAILED, ML_LEGIT, ml_flag(0.5), ml_flag(0.99)]
    intel_options = [[], [CLEAN], [HIT], [FAILED]]
    for kind, h, ml, intel, homepage in itertools.product(
            ["url", "text"], [0, 30, 60, 100], ml_options, intel_options, [False, True]):
        a = run(kind=kind, h=h, ml=ml, intel=intel, homepage=homepage)
        has_hit = any(e.listed_malicious for e in intel)
        ml_flagged = ml.status == "completed" and ml.flagged
        context = (kind, h, ml, intel, homepage)
        assert (a.verdict == Verdict.MALICIOUS) == has_hit, context
        if a.verdict == Verdict.SAFE:
            assert kind == "url" and homepage and h == 0 and not ml_flagged and not has_hit, context
        bands = {Verdict.SAFE: (0, 10), Verdict.UNVERIFIED: (0, 39),
                 Verdict.SUSPICIOUS: (50, 89), Verdict.MALICIOUS: (90, 100)}
        low, high = bands[a.verdict]
        assert low <= a.risk_score <= high, context


# ---- URL scanner + official sites ----

@pytest.mark.parametrize("url", [
    "https://www.paypal.com/", "https://paypal.com", "https://www.wikipedia.org/",
])
def test_official_homepages_are_recognised(url):
    assert is_official_homepage(url) is True


@pytest.mark.parametrize("url", [
    "http://www.paypal.com/", "https://www.paypal.com/signin",
    "https://paypal.com.evil.example.net/", "https://www.paypal.com/?next=https://evil.example",
    "https://user@www.paypal.com/", "https://www.paypal.com:8443/",
    "https://login.paypal.com/", "https://www.example.com/",
])
def test_everything_else_is_not_an_official_homepage(url):
    assert is_official_homepage(url) is False


def test_scanner_gives_safe_only_for_official_homepage():
    assert scan_url("https://www.paypal.com/").verdict == Verdict.SAFE


def test_official_domain_deep_link_is_unverified_with_a_note():
    result = scan_url("https://www.paypal.com/signin")
    assert result.verdict == Verdict.UNVERIFIED
    assert any("known official site" in r for r in result.reasons)


@pytest.mark.parametrize("url", [
    "http://www.paypal.com/", "https://paypal.com.evil.example.net/", "https://example.com/",
])
def test_lookalikes_and_unknown_sites_are_never_safe(url):
    assert scan_url(url).verdict != Verdict.SAFE