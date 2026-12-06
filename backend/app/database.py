"""SQLite storage for scan history (SQLAlchemy 2.0 style)."""
import json
from datetime import datetime, timezone

from sqlalchemy import DateTime, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import (
    DeclarativeBase, Mapped, Session, mapped_column, sessionmaker,
)

from .config import settings
from .schemas import ScanResult, Verdict

_connect_args = (
    {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
)
engine = create_engine(settings.database_url, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False)


class Base(DeclarativeBase):
    pass


class ScanRecord(Base):
    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_type: Mapped[str] = mapped_column(String(10))            # "url" or "text"
    input_redacted: Mapped[str] = mapped_column(String(500))      # never the raw input
    verdict: Mapped[str] = mapped_column(String(15), index=True)
    risk_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reasons: Mapped[str] = mapped_column(Text)                    # JSON list
    timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), index=True
    )


def init_db() -> None:
    Base.metadata.create_all(engine)


def get_db():
    """FastAPI dependency: one database session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def save_scan(db: Session, scan_type: str, stored_input: str, result: ScanResult) -> ScanRecord:
    record = ScanRecord(
        scan_type=scan_type,
        input_redacted=stored_input,
        verdict=result.verdict.value,
        risk_score=result.risk_score,
        reasons=json.dumps(result.reasons),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_history(
    db: Session,
    verdict: Verdict | None,
    scan_type: str | None,
    limit: int,
    offset: int,
) -> tuple[int, list[ScanRecord]]:
    stmt = select(ScanRecord)
    if verdict is not None:
        stmt = stmt.where(ScanRecord.verdict == verdict.value)
    if scan_type is not None:
        stmt = stmt.where(ScanRecord.scan_type == scan_type)

    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(
        stmt.order_by(ScanRecord.timestamp.desc(), ScanRecord.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return total, list(rows)


def get_stats(db: Session) -> tuple[int, dict[str, int]]:
    counts = {v.value: 0 for v in Verdict}
    rows = db.execute(
        select(ScanRecord.verdict, func.count()).group_by(ScanRecord.verdict)
    ).all()
    for verdict, n in rows:
        counts[verdict] = n
    return sum(counts.values()), counts