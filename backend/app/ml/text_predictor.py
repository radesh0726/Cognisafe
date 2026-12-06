"""Production inference for the message model. Only LOADS a trained model.

Training lives in training/train_text_model.py. If no usable model exists, the
predictor reports itself unavailable instead of guessing.

Security note: model files are pickles. Only load files you trained yourself.
"""
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..config import TEXT_MODEL_FILE, settings
from .text_preprocessing import PREPROCESS_VERSION, clean_text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextPrediction:
    label: str                       # "legitimate", "spam" or "phishing"
    scam_score: float                # 1 - P(legitimate). Model output, NOT calibrated.
    probabilities: dict[str, float]  # model outputs per class, NOT calibrated
    model_name: str


class TextPredictor:
    def __init__(self, bundle: dict | None = None, reason: str = "Model not loaded."):
        self._bundle = bundle
        self.reason = "" if bundle else reason

    @classmethod
    def unavailable(cls, reason: str) -> "TextPredictor":
        return cls(None, reason)

    @classmethod
    def load(cls, path: Path) -> "TextPredictor":
        if not path.exists():
            return cls.unavailable("Model file not found. Train it with training/train_text_model.py.")
        try:
            import joblib
            bundle = joblib.load(path)
        except Exception as exc:
            logger.warning("Could not load text model: %s", type(exc).__name__)
            return cls.unavailable(f"Model file could not be loaded ({type(exc).__name__}). Retrain it.")
        if not isinstance(bundle, dict) or "model" not in bundle:
            return cls.unavailable("Model file has an unexpected format. Retrain it.")
        if bundle.get("preprocess_version") != PREPROCESS_VERSION:
            return cls.unavailable("Model was trained with different text cleaning. Retrain it.")
        classes = bundle.get("classes")
        if not isinstance(classes, list) or "legitimate" not in classes or len(classes) < 2:
            return cls.unavailable("Model file lacks a usable class list. Retrain it.")
        return cls(bundle)

    @property
    def available(self) -> bool:
        return self._bundle is not None

    def predict(self, text: str) -> TextPrediction | None:
        """Returns None if unavailable."""
        if not self.available:
            return None
        classes = self._bundle["classes"]
        proba = self._bundle["model"].predict_proba([clean_text(text)])[0]
        if len(proba) != len(classes):
            raise RuntimeError("Model output does not match its class list.")
        label = classes[int(proba.argmax())]
        scam_score = 1.0 - float(proba[classes.index("legitimate")])
        return TextPrediction(
            label=label,
            scam_score=scam_score,
            probabilities={c: float(p) for c, p in zip(classes, proba)},
            model_name=self._bundle["model_name"],
        )


@lru_cache(maxsize=1)
def get_text_predictor() -> TextPredictor:
    """Loaded once per server run. Restart the server after retraining."""
    return TextPredictor.load(settings.models_dir / TEXT_MODEL_FILE)