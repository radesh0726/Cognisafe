from contextlib import asynccontextmanager
import json
from typing import Literal

from fastapi import Depends, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from .config import settings, URL_MODEL_FILE, TEXT_MODEL_FILE
from .database import get_db, get_history, get_stats, init_db, save_scan
from .ml.url_predictor import get_url_predictor
from .ml.text_predictor import get_text_predictor
from .redaction import redact_url
from .scanner import scan_url
from .schemas import (
    HistoryItem, HistoryResponse, ScanResponse, StatsResponse,
    TextScanRequest, UrlScanRequest, Verdict,
)
from .text_scanner import scan_text


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # creates the tables on startup if they don't exist
    yield


app = FastAPI(
    title="COGNISAFE API",
    description="Detect. Analyse. Prevent. Protect.",
    version="3.0.0-dev",
    lifespan=lifespan,
)

# CORS: restricted to known origins. The Chrome extension origin is added in Phase 9.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(Exception)
async def unhandled_error(request, exc):
    # Never leak internals (stack traces, file paths) to the client.
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "detail": "Something went wrong. The scan was not completed."},
    )

def _model_status(predictor, filename: str) -> str:
    if predictor.available:
        return "available"
    exists = (settings.models_dir / filename).exists()
    return "failed_to_load" if exists else "not_trained"

@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": app.version,
        "ml_models": {
                          "url_model": _model_status(get_url_predictor(), URL_MODEL_FILE),
            "text_model": _model_status(get_text_predictor(), TEXT_MODEL_FILE),
        },
        "threat_intel_keys_configured": {
            "google_safe_browsing": bool(settings.google_safe_browsing_api_key),
            "phishtank": bool(settings.phishtank_api_key),
            "urlhaus": bool(settings.urlhaus_auth_key),
        },
    }


@app.post("/api/scan/url", response_model=ScanResponse)
def scan_url_endpoint(req: UrlScanRequest, db: Session = Depends(get_db)):
    result = scan_url(req.url)
    record = save_scan(db, "url", redact_url(req.url), result)
    return ScanResponse(**result.model_dump(), scan_id=record.id)


@app.post("/api/scan/text", response_model=ScanResponse)
def scan_text_endpoint(req: TextScanRequest, db: Session = Depends(get_db)):
    result = scan_text(req.text)
    record = save_scan(db, "text", result.input, result)  # result.input is already redacted
    return ScanResponse(**result.model_dump(), scan_id=record.id)


@app.get("/api/history", response_model=HistoryResponse)
def history_endpoint(
    verdict: Verdict | None = None,
    scan_type: Literal["url", "text"] | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    total, rows = get_history(db, verdict, scan_type, limit, offset)
    items = [
        HistoryItem(
            id=r.id,
            scan_type=r.scan_type,
            input=r.input_redacted,
            verdict=r.verdict,
            risk_score=r.risk_score,
            reasons=json.loads(r.reasons),
            timestamp=r.timestamp,
        )
        for r in rows
    ]
    return HistoryResponse(total=total, items=items)


@app.get("/api/stats", response_model=StatsResponse)
def stats_endpoint(db: Session = Depends(get_db)):
    total, counts = get_stats(db)
    return StatsResponse(total_scans=total, verdict_counts=counts)
