"""Production inference for the URL model. This file only LOADS a trained model.

Training lives in training/train_url_model.py. If no usable model exists, the
predictor reports itself as unavailable instead of guessing.

Security note: model files are pickles. Only load files you trained yourself.
"""
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..config import URL_MODEL_FILE, settings
from .feature_extraction import FEATURE_NAMES, features_vector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MlPrediction:
    label: str              # "phishing" or "legitimate"
    phishing_score: float   # model output in 0..1. NOT a calibrated probability.
    model_name: str


class UrlPredictor:
    def __init__(self, bundle: dict | None = None, reason: str = "Model not loaded."):
        self._bundle = bundle
        self.reason = "" if bundle else reason

    @classmethod
    def unavailable(cls, reason: str) -> "UrlPredictor":
        return cls(None, reason)

    @classmethod
    def load(cls, path: Path) -> "UrlPredictor":
        if not path.exists():
            return cls.unavailable("Model file not found. Train it with training/train_url_model.py.")
        try:
            import joblib
            bundle = joblib.load(path)
        except Exception as exc:
            logger.warning("Could not load URL model: %s", type(exc).__name__)
            return cls.unavailable(f"Model file could not be loaded ({type(exc).__name__}). Retrain it.")
        if not isinstance(bundle, dict) or "model" not in bundle:
            return cls.unavailable("Model file has an unexpected format. Retrain it.")
        if bundle.get("feature_names") != FEATURE_NAMES:
            return cls.unavailable("Model was trained with a different feature set. Retrain it.")
        return cls(bundle)

    @property
    def available(self) -> bool:
        return self._bundle is not None

    def predict(self, url: str) -> MlPrediction | None:
        """Returns None if unavailable. Raises ValueError for an unparseable URL."""
        if not self.available:
            return None
        vector = features_vector(url)
        score = float(self._bundle["model"].predict_proba([vector])[0][1])
        label = "phishing" if score >= self._bundle.get("threshold", 0.5) else "legitimate"
        return MlPrediction(label=label, phishing_score=score, model_name=self._bundle["model_name"])


@lru_cache(maxsize=1)
def get_url_predictor() -> UrlPredictor:
    """Loaded once per server run. Restart the server after retraining."""
    return UrlPredictor.load(settings.models_dir / URL_MODEL_FILE)