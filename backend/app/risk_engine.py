"""Hybrid risk engine: combines evidence from independent layers into ONE verdict.

Layers:
  1. Threat intelligence (Phase 10): confirmed listings by trusted sources
  2. Machine learning: trained URL / message models (uncalibrated outputs)
  3. Rule-based heuristics: hand-written checks with hand-set weights

It does NOT average scores. The rules are in assess(); the reasoning is in
docs/RISK_STRATEGY.md. If you change a rule, update that file and the tests.
"""
from dataclasses import dataclass

from .heuristics import Finding
from .schemas import Verdict

STRATEGY_VERSION = 1
HEURISTIC_SUSPICIOUS_AT = 50    # rules alone are enough for SUSPICIOUS
HEURISTIC_SUPPORTING_AT = 25    # rules this strong "agree with" an ML flag
ML_HIGH_SCORE = 0.90            # hand-set ordinal cut-off, NOT a calibrated probability
UNVERIFIED_SCORE_CAP = 39
SUSPICIOUS_SCORE_CAP = 89

RISK_SCORE_MEANING = (
    "An ordinal indicator of the warning signs found, not a probability. "
    "0 means no warning signs were found, which is NOT the same as safe. "
    "The verdict is the headline result."
)

_INTEL_NAMES = {
    "google_safe_browsing": "Google Safe Browsing",
    "phishtank": "PhishTank",
    "urlhaus": "URLhaus",
}


@dataclass(frozen=True)
class HeuristicEvidence:
    status: str = "completed"          # completed | failed
    score: int = 0
    findings: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class MlEvidence:
    status: str = "unavailable"        # completed | unavailable | failed
    flagged: bool = False              # model says phishing/spam
    label: str | None = None
    score: float | None = None         # model output, NOT a probability
    model_name: str | None = None


@dataclass(frozen=True)
class IntelEvidence:
    source: str                        # e.g. "google_safe_browsing"
    status: str                        # completed | unavailable | failed | not_implemented
    listed_malicious: bool = False
    detail: str = ""


@dataclass(frozen=True)
class EmbeddedLink:
    url: str                           # redacted form
    verdict: Verdict
    risk_score: int | None = None


@dataclass(frozen=True)
class Assessment:
    verdict: Verdict
    risk_score: int
    confidence: str                    # high | medium | low | n/a
    rule: str                          # which rule decided
    reasons: list[str]
    recommended_action: str
    checks: dict[str, str]
    details: dict


def _pretty(source: str) -> str:
    return _INTEL_NAMES.get(source, source)


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _intel_overall(intel: list[IntelEvidence]) -> str:
    if not intel:
        return "not_implemented"
    statuses = {e.status for e in intel}
    if "completed" in statuses:
        return "completed"
    if "failed" in statuses:
        return "failed"
    if statuses == {"not_implemented"}:
        return "not_implemented"
    return "unavailable"


def _ml_reason(kind: str, ml: MlEvidence) -> str:
    if kind == "url":
        return "The machine-learning model classified this link as resembling known phishing links."
    return (f"The machine-learning model classified this message as {ml.label}, "
            "because it resembles unwanted or scam messages it was trained on.")


def _action(verdict: Verdict, kind: str, confidence: str) -> str:
    if verdict == Verdict.MALICIOUS:
        if kind == "url":
            return ("Do not open this link. If you already did, do not enter anything and "
                    "change the passwords of any accounts you used there.")
        return "Do not click any links or reply. Delete the message, and report it if you can."
    if verdict == Verdict.SUSPICIOUS:
        base = (
            "Do not enter passwords or payment information on this site. "
            "Avoid opening it unless you can verify it another way."
            if kind == "url" else
            "Do not click links, share OTPs, passwords or card details, "
            "or send money based on this message."
        )
        return ("Treat this as a likely scam. " + base) if confidence == "high" else base
    if verdict == Verdict.SAFE:
        return ("This is a known site's front page. Pages and links inside a site can still "
                "be unsafe, so always check the address before signing in.")
    if kind == "url":
        return ("Do not treat this link as verified safe. Avoid entering passwords or "
                "payment details unless you trust the sender.")
    return ("Do not click links, share OTPs or passwords, or send money unless you have "
            "verified the sender through another channel.")


def assess(
    *,
    kind: str,                                   # "url" or "text"
    heuristics: HeuristicEvidence,
    ml: MlEvidence,
    intel: tuple[IntelEvidence, ...] | list[IntelEvidence] = (),
    embedded: tuple[EmbeddedLink, ...] | list[EmbeddedLink] = (),
    official_homepage: bool = False,
    official_domain: bool = False,
) -> Assessment:
    noun = "link" if kind == "url" else "message"
    intel = list(intel)
    embedded = list(embedded)

    h_ok = heuristics.status == "completed"
    h_score = heuristics.score if h_ok else 0
    h_reasons = [f.message for f in heuristics.findings] if h_ok else []
    ml_ok = ml.status == "completed"
    ml_flagged = ml_ok and ml.flagged
    ml_high = ml_flagged and ml.score is not None and ml.score >= ML_HIGH_SCORE
    intel_ok = [e for e in intel if e.status == "completed"]
    intel_hits = [e for e in intel_ok if e.listed_malicious]
    bad_links = [l for l in embedded if l.verdict == Verdict.MALICIOUS]

    ml_reason = [_ml_reason(kind, ml)] if ml_flagged else []
    intel_clean_note = (
        ["Threat-intelligence sources do not list it, but new scams are often not listed yet."]
        if intel_ok and not intel_hits else []
    )

    # ---- rule 1: confirmed by a trusted threat-intelligence source ----
    if intel_hits:
        verdict, rule, confidence = Verdict.MALICIOUS, "intel_confirmed_malicious", "high"
        score = 100 if len(intel_hits) >= 2 else 95
        names = _join([_pretty(e.source) for e in intel_hits])
        reasons = [f"A trusted threat-intelligence source ({names}) lists this {noun} as malicious."]
        if [e for e in intel_ok if not e.listed_malicious]:
            reasons.append("Other sources did not list it. A listing is treated as decisive "
                           "because blocklists have gaps.")
        reasons += h_reasons + ml_reason

    # ---- rule 2: a link inside a message is confirmed malicious ----
    elif bad_links:
        verdict, rule, confidence, score = Verdict.MALICIOUS, "embedded_link_malicious", "high", 95
        shown = ", ".join(l.url for l in bad_links[:3])
        reasons = [f"A link in this message ({shown}) is confirmed malicious."] + h_reasons + ml_reason

    # ---- rule 3: ML and rules agree ----
    elif ml_flagged and h_score >= HEURISTIC_SUPPORTING_AT:
        verdict, rule, confidence = Verdict.SUSPICIOUS, "ml_and_rules_agree", "high"
        score = min(SUSPICIOUS_SCORE_CAP, max(h_score, 70))
        reasons = (h_reasons + ml_reason + intel_clean_note +
                   ["Two independent checks (rules and the machine-learning model) agree, "
                    "which raises confidence."])

    # ---- rule 4: rules alone are strong ----
    elif h_score >= HEURISTIC_SUSPICIOUS_AT:
        verdict, rule, confidence = Verdict.SUSPICIOUS, "rules_only", "medium"
        score = min(SUSPICIOUS_SCORE_CAP, h_score)
        reasons = list(h_reasons)
        if ml_ok and not ml_flagged:
            reasons.append("The machine-learning model did not flag it, but the rule-based "
                           "checks found warning signs.")
        reasons += intel_clean_note

    # ---- rule 5: verified official homepage vs a lone ML flag: conflict ----
    elif ml_flagged and official_homepage:
        verdict, rule, confidence, score = Verdict.UNVERIFIED, "conflict_verified_site_vs_ml", "n/a", 25
        reasons = ml_reason + [
            "This is the front page of a known official website, but the model flagged it. "
            "These signals conflict, so it is unverified."
        ]

    # ---- rule 6: ML flag alone ----
    elif ml_flagged:
        verdict, rule = Verdict.SUSPICIOUS, "ml_only"
        confidence, score = ("medium", 60) if ml_high else ("low", 50)
        reasons = (ml_reason + h_reasons + intel_clean_note +
                   ["No other check supports this, so treat it as a caution rather than "
                    "a confirmed threat."])

    # ---- rule 7: positive evidence (URLs only) ----
    elif kind == "url" and official_homepage and h_ok and h_score == 0 and not heuristics.findings:
        verdict, rule, score = Verdict.SAFE, "verified_official_homepage", 5
        confidence = "high" if (ml_ok and intel_ok) else "medium"
        reasons = ["This is the front page of a known official website that uses HTTPS, "
                   "and no warning signs were found."]
        reasons.append("Threat-intelligence sources do not list it." if intel_ok
                       else "Threat-intelligence checks were not available.")
        if ml_ok:
            reasons.append("The machine-learning model did not flag it.")

    # ---- rule 8: not enough evidence ----
    else:
        verdict, rule, confidence = Verdict.UNVERIFIED, "insufficient_evidence", "n/a"
        score = min(h_score, UNVERIFIED_SCORE_CAP)
        reasons = list(h_reasons)
        if kind == "url" and official_domain and not official_homepage:
            reasons.append("The domain belongs to a known official site, but this specific page "
                           "could not be verified (some official sites host content from anyone).")
        missing = []
        if not ml_ok:
            missing.append("the machine-learning model")
        if not intel_ok:
            missing.append("threat-intelligence checks")
        if not h_ok:
            missing.append("the rule-based checks")
        if missing:
            sentence = _join(missing)
            reasons.append(f"{sentence[0].upper() + sentence[1:]} could not be used, so this "
                           f"{noun} is unverified, not confirmed safe.")
        else:
            reasons.append(f"No strong warning signs were found, but nothing positively verified "
                           f"this {noun} either, so it is unverified, not confirmed safe.")

    checks = {
        "ml_model": ml.status,
        "local_heuristics": heuristics.status,
        "threat_intelligence": _intel_overall(intel),
    }
    for e in intel:
        checks[e.source] = e.status

    details = {
        "strategy_version": STRATEGY_VERSION,
        "rule": rule,
        "confidence": confidence,
        "risk_score_meaning": RISK_SCORE_MEANING,
        "threat_intelligence": [
            {"source": e.source, "status": e.status, "listed_malicious": e.listed_malicious}
            for e in intel
        ],
        "ml": {
            "status": ml.status,
            "flagged": ml_flagged,
            "label": ml.label,
            "score": round(ml.score, 4) if ml.score is not None else None,
            "model": ml.model_name,
            "note": "Model output, not a calibrated probability.",
        },
        "heuristics": {
            "status": heuristics.status,
            "score": h_score,
            "findings": [{"id": f.id, "severity": f.severity, "points": f.points}
                         for f in heuristics.findings],
            "note": "Weights are hand-set; the score is not a probability.",
        },
        "embedded_links": [
            {"url": l.url, "verdict": l.verdict.value, "risk_score": l.risk_score}
            for l in embedded
        ],
    }

    return Assessment(
        verdict=verdict, risk_score=score, confidence=confidence, rule=rule,
        reasons=reasons, recommended_action=_action(verdict, kind, confidence),
        checks=checks, details=details,
    )