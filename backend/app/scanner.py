"""URL scanner: gathers evidence from each layer, then lets the risk engine decide.

Layers: rule-based heuristics, the trained URL model, and threat intelligence
(placeholder until Phase 10). See docs/RISK_STRATEGY.md.
"""
from . import threat_intelligence
from .heuristics import analyze_url
from .ml.url_predictor import MlPrediction, get_url_predictor
from .official_sites import is_official_domain, is_official_homepage
from .risk_engine import HeuristicEvidence, MlEvidence, assess
from .schemas import ScanResult


def _run_ml(url: str) -> tuple[MlPrediction | None, str]:
    predictor = get_url_predictor()
    if not predictor.available:
        return None, "unavailable"
    try:
        return predictor.predict(url), "completed"
    except Exception:
        return None, "failed"


def scan_url(url: str) -> ScanResult:
    h = analyze_url(url)
    pred, ml_status = _run_ml(url)

    a = assess(
        kind="url",
        heuristics=HeuristicEvidence("completed", h.score, tuple(h.findings)),
        ml=MlEvidence(
            status=ml_status,
            flagged=pred is not None and pred.label == "phishing",
            label=pred.label if pred else None,
            score=pred.phishing_score if pred else None,
            model_name=pred.model_name if pred else None,
        ),
        intel=threat_intelligence.check_url(url),
        official_homepage=is_official_homepage(url),
        official_domain=is_official_domain(url),
    )
    return ScanResult(
        verdict=a.verdict,
        risk_score=a.risk_score,
        input=url,
        ml_prediction=pred.label if pred else None,
        reasons=a.reasons,
        recommended_action=a.recommended_action,
        checks=a.checks,
        details=a.details,
    )