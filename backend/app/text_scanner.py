"""Message scanner: gathers evidence, then lets the risk engine decide.

Evidence: rule-based message analysis, the trained message model, and every link
found in the message (each run through the full URL pipeline).

A message can never be SAFE: text analysis cannot prove a message is genuine.
The message is processed in memory. Only a masked preview is stored, and links
are kept only in redacted form (no query strings).
"""
from .ml.text_predictor import TextPrediction, get_text_predictor
from .redaction import redact_text, redact_url
from .risk_engine import EmbeddedLink, HeuristicEvidence, MlEvidence, assess
from .scanner import scan_url
from .schemas import ScanResult, UrlScanRequest
from .text_heuristics import analyze_text, extract_urls


def _run_ml(text: str) -> tuple[TextPrediction | None, str]:
    predictor = get_text_predictor()
    if not predictor.available:
        return None, "unavailable"
    try:
        return predictor.predict(text), "completed"
    except Exception:
        return None, "failed"


def scan_text(text: str) -> ScanResult:
    links: list[EmbeddedLink] = []
    for url in extract_urls(text):
        try:
            UrlScanRequest(url=url)          # skip anything that isn't a valid http(s) link
        except ValueError:
            continue
        result = scan_url(url)
        links.append(EmbeddedLink(url=redact_url(url), verdict=result.verdict,
                                  risk_score=result.risk_score))

    h = analyze_text(text, links)
    pred, ml_status = _run_ml(text)

    a = assess(
        kind="text",
        heuristics=HeuristicEvidence("completed", h.score, tuple(h.findings)),
        ml=MlEvidence(
            status=ml_status,
            flagged=pred is not None and pred.label != "legitimate",
            label=pred.label if pred else None,
            score=pred.scam_score if pred else None,
            model_name=pred.model_name if pred else None,
        ),
        embedded=links,
    )
    return ScanResult(
        verdict=a.verdict,
        risk_score=a.risk_score,
        input=redact_text(text),             # only a masked preview is echoed back and stored
        ml_prediction=pred.label if pred else None,
        reasons=a.reasons,
        recommended_action=a.recommended_action,
        checks=a.checks,
        details=a.details,
    )