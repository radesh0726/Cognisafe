import pytest

from app.ml.text_predictor import TextPrediction, TextPredictor
from app.ml.text_preprocessing import MAX_CHARS, PREPROCESS_VERSION, clean_text
from app.schemas import Verdict
from app.text_scanner import scan_text


class FakePredictor:
    available = True

    def __init__(self, label: str):
        scam = 0.02 if label == "legitimate" else 0.97
        self._result = TextPrediction(label, scam, {label: 1 - 0.01}, "fake_model")

    def predict(self, text):
        return self._result


class BrokenPredictor:
    available = True

    def predict(self, text):
        raise RuntimeError("boom")


def use(monkeypatch, predictor):
    monkeypatch.setattr("app.text_scanner.get_text_predictor", lambda: predictor)


# ---- cleaning ----

def test_clean_text_masks_links_numbers_and_emails():
    out = clean_text("Click http://evil.example/login now, OTP 482913, mail a@b.com")
    assert "urltoken" in out and "evil" not in out
    assert "numtoken" in out and "482913" not in out
    assert "emailtoken" in out


def test_clean_text_keeps_scam_symbols_as_tokens():
    tokens = clean_text("WIN £1000 NOW!!").split()
    assert "£" in tokens
    assert tokens.count("!") == 2
    assert "win" in tokens


def test_clean_text_edge_cases():
    assert clean_text("") == ""
    assert len(clean_text("a" * 10000)) <= MAX_CHARS


# ---- loading ----

def test_missing_model_file_is_unavailable(tmp_path):
    p = TextPredictor.load(tmp_path / "nope.joblib")
    assert p.available is False
    assert p.predict("hello") is None


def test_corrupt_model_file_is_unavailable(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    assert TextPredictor.load(bad).available is False


def tiny_bundle(**overrides):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    texts = ["hello how are you", "see you at lunch", "win free prize now click",
             "claim your free reward now", "verify your account password urgently",
             "your bank account suspended verify login"]
    labels = ["legitimate", "legitimate", "spam", "spam", "phishing", "phishing"]
    pipe = Pipeline([("features", TfidfVectorizer(min_df=1)),
                     ("clf", LogisticRegression(max_iter=1000))]).fit(texts, labels)
    bundle = {"model": pipe, "model_name": "tiny_test_model", "classes": list(pipe.classes_),
              "preprocess_version": PREPROCESS_VERSION}
    bundle.update(overrides)
    return bundle


def test_valid_model_round_trip(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    path = tmp_path / "m.joblib"
    joblib.dump(tiny_bundle(), path)

    predictor = TextPredictor.load(path)
    assert predictor.available is True
    result = predictor.predict("win a free prize now")
    assert result.label in ("legitimate", "spam", "phishing")
    assert 0.0 <= result.scam_score <= 1.0
    assert sum(result.probabilities.values()) == pytest.approx(1.0)


def test_wrong_preprocess_version_is_unavailable(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    path = tmp_path / "old.joblib"
    joblib.dump(tiny_bundle(preprocess_version=PREPROCESS_VERSION + 99), path)
    assert TextPredictor.load(path).available is False


def test_model_without_legitimate_class_is_unavailable(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    path = tmp_path / "nolegit.joblib"
    joblib.dump(tiny_bundle(classes=["spam", "phishing"]), path)
    assert TextPredictor.load(path).available is False


# ---- how the scanner uses the model ----

@pytest.mark.parametrize("label", ["spam", "phishing"])
def test_flagged_message_is_suspicious_never_malicious(monkeypatch, label):
    use(monkeypatch, FakePredictor(label))
    result = scan_text("Claim your prize now")
    assert result.verdict == Verdict.SUSPICIOUS
    assert result.ml_prediction == label
    assert result.checks["ml_model"] == "completed"


def test_legitimate_prediction_is_still_not_safe(monkeypatch):
    use(monkeypatch, FakePredictor("legitimate"))
    result = scan_text("See you at lunch")
    assert result.verdict == Verdict.UNVERIFIED
    assert result.ml_prediction == "legitimate"


def test_model_failure_is_reported_and_scan_still_works(monkeypatch):
    use(monkeypatch, BrokenPredictor())
    result = scan_text("hello")
    assert result.checks["ml_model"] == "failed"
    assert result.verdict == Verdict.UNVERIFIED


def test_unavailable_model_is_reported():
    result = scan_text("hello")
    assert result.checks["ml_model"] == "unavailable"
    assert result.ml_prediction is None
    assert result.verdict == Verdict.UNVERIFIED


def test_preview_never_contains_the_otp(monkeypatch):
    use(monkeypatch, FakePredictor("legitimate"))
    result = scan_text("Your OTP is 482913, do not share it")
    assert "482913" not in result.input