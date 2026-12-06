"""Test setup: every test gets a fresh in-memory database, never your real one,
and the real ML models are switched off so tests don't depend on your training."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.ml.text_predictor import TextPredictor
from app.ml.url_predictor import UrlPredictor


@pytest.fixture(autouse=True)
def no_real_ml_models(monkeypatch):
    monkeypatch.setattr(
        "app.scanner.get_url_predictor",
        lambda: UrlPredictor.unavailable("disabled in tests"),
    )
    monkeypatch.setattr(
        "app.text_scanner.get_text_predictor",
        lambda: TextPredictor.unavailable("disabled in tests"),
    )


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    # Not using "with TestClient(...)" on purpose: that would run the startup
    # hook and create the real cognisafe.db file during tests.
    yield TestClient(app)
    app.dependency_overrides.clear()