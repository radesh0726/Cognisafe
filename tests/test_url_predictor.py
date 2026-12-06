import pytest

from app.ml.feature_extraction import FEATURE_NAMES
from app.ml.url_predictor import MlPrediction, UrlPredictor
from app.scanner import scan_url
from app.schemas import Verdict


class FakePredictor:
    available = True

    def __init__(self, label: str, score: float):
        self._result = MlPrediction(label, score, "fake_model")

    def predict(self, url):
        return self._result


class BrokenPredictor:
    available = True

    def predict(self, url):
        raise RuntimeError("boom")


def use(monkeypatch, predictor):
    monkeypatch.setattr("app.scanner.get_url_predictor", lambda: predictor)


# ---- loading ----

def test_missing_model_file_is_unavailable(tmp_path):
    p = UrlPredictor.load(tmp_path / "nope.joblib")
    assert p.available is False
    assert p.predict("https://example.com") is None
    assert "not found" in p.reason.lower()


def test_corrupt_model_file_is_unavailable(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a model")
    assert UrlPredictor.load(bad).available is False


def test_wrong_feature_set_is_unavailable(tmp_path):
    joblib = pytest.importorskip("joblib")
    path = tmp_path / "old.joblib"
    joblib.dump({"model": object(), "feature_names": ["something_else"]}, path)
    assert UrlPredictor.load(path).available is False


def test_valid_model_file_round_trip(tmp_path):
    joblib = pytest.importorskip("joblib")
    np = pytest.importorskip("numpy")
    from sklearn.linear_model import LogisticRegression

    rng = np.random.RandomState(0)
    X = rng.rand(40, len(FEATURE_NAMES))
    y = [0, 1] * 20
    model = LogisticRegression().fit(X, y)
    path = tmp_path / "m.joblib"
    joblib.dump(
        {"model": model, "model_name": "tiny_test_model",
         "feature_names": FEATURE_NAMES, "threshold": 0.5},
        path,
    )

    predictor = UrlPredictor.load(path)
    assert predictor.available is True
    result = predictor.predict("https://example.com/login")
    assert result.label in ("phishing", "legitimate")
    assert 0.0 <= result.phishing_score <= 1.0
    assert result.model_name == "tiny_test_model"


# ---- how the scanner uses the model ----

def test_ml_phishing_alone_gives_suspicious_never_malicious(monkeypatch):
    use(monkeypatch, FakePredictor("phishing", 0.97))
    result = scan_url("https://example.com")
    assert result.verdict == Verdict.SUSPICIOUS
    assert result.ml_prediction == "phishing"
    assert result.checks["ml_model"] == "completed"
    assert result.verdict != Verdict.MALICIOUS


def test_ml_legitimate_is_still_not_safe(monkeypatch):
    use(monkeypatch, FakePredictor("legitimate", 0.02))
    result = scan_url("https://example.com")
    assert result.verdict == Verdict.UNVERIFIED
    assert result.ml_prediction == "legitimate"


def test_rules_still_apply_when_ml_says_legitimate(monkeypatch):
    use(monkeypatch, FakePredictor("legitimate", 0.02))
    result = scan_url("http://paypal-secure-login.com/verify")
    assert result.verdict == Verdict.SUSPICIOUS


def test_ml_failure_is_reported_and_scan_still_works(monkeypatch):
    use(monkeypatch, BrokenPredictor())
    result = scan_url("https://example.com")
    assert result.checks["ml_model"] == "failed"
    assert result.ml_prediction is None
    assert result.verdict == Verdict.UNVERIFIED