"""Load packaged model and run predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.constants import FEATURE_COLUMNS
from src.features import input_feature_names

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "heart_pipeline.joblib"


def model_path(root: Path | None = None) -> Path:
    if root is not None:
        return root / "models" / "heart_pipeline.joblib"
    env = __import__("os").environ.get("MODEL_PATH")
    if env:
        return Path(env)
    return DEFAULT_MODEL_PATH


def load_pipeline(path: Path | None = None) -> Any:
    path = path or model_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run training first: python -m src.train"
        )
    return joblib.load(path)


def _to_frame(records: list[dict[str, Any]] | dict[str, Any]) -> pd.DataFrame:
    if isinstance(records, dict):
        records = [records]
    frame = pd.DataFrame(records)
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    return frame[FEATURE_COLUMNS]


def predict(
    pipeline: Any,
    records: list[dict[str, Any]] | dict[str, Any],
) -> list[dict[str, Any]]:
    frame = _to_frame(records)
    probabilities = pipeline.predict_proba(frame)[:, 1]
    labels = (probabilities >= 0.5).astype(int)
    results: list[dict[str, Any]] = []
    for label, prob in zip(labels, probabilities):
        results.append(
            {
                "prediction": int(label),
                "confidence": float(prob if label == 1 else 1.0 - prob),
                "risk_probability": float(prob),
            }
        )
    return results


def predict_from_array(pipeline: Any, x: np.ndarray) -> np.ndarray:
    """Predict class labels from a 2D feature array (tests)."""
    frame = pd.DataFrame(x, columns=input_feature_names())
    return pipeline.predict(frame)
