"""Pydantic models: validate incoming requests and shape outgoing responses."""
from datetime import datetime
from enum import Enum
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator


class Verdict(str, Enum):
    SAFE = "SAFE"
    SUSPICIOUS = "SUSPICIOUS"
    MALICIOUS = "MALICIOUS"
    UNVERIFIED = "UNVERIFIED"


class UrlScanRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        v = v.strip()
        if any(c.isspace() or ord(c) < 32 for c in v):
            raise ValueError("URL must not contain spaces or control characters")
        parts = urlsplit(v)
        _ = parts.port  # raises ValueError for a bad port, so the request is rejected (422)
        if parts.scheme not in ("http", "https"):
            raise ValueError("URL must start with http:// or https://")
        if not parts.hostname:
            raise ValueError("URL must include a domain name")
        return v


class TextScanRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Text must not be empty")
        return v


class ScanResult(BaseModel):
    """What a scanner returns."""
    verdict: Verdict
    risk_score: int | None = Field(default=None, ge=0, le=100)
    input: str
    ml_prediction: str | None = None
    reasons: list[str]
    recommended_action: str
    checks: dict[str, str]
    details: dict[str, Any] | None = None   # technical details for the expandable section


class ScanResponse(ScanResult):
    """What the API returns: a scanner result plus the saved record's id."""
    scan_id: int


class HistoryItem(BaseModel):
    id: int
    scan_type: str
    input: str
    verdict: Verdict
    risk_score: int | None
    reasons: list[str]
    timestamp: datetime  # stored in UTC


class HistoryResponse(BaseModel):
    total: int
    items: list[HistoryItem]


class StatsResponse(BaseModel):
    total_scans: int
    verdict_counts: dict[str, int]