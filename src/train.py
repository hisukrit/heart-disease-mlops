"""Train classifiers with MLflow tracking and save the best pipeline."""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from src.constants import FEATURE_COLUMNS
from src.data_processing import build_clean_dataset, train_test_split_data
from src.features import logistic_regression_pipeline, random_forest_pipeline

MLFLOW_EXPERIMENT = "heart-disease-classification"
MODEL_FILENAME = "heart_pipeline.joblib"


def default_tracking_uri(root: Path) -> str:
    """
    Default: local ./mlruns (works without SQLAlchemy; MLflow 3+ needs opt-in).
    For SQLite instead: export MLFLOW_TRACKING_URI=sqlite:///$(pwd)/mlflow.db
    and pip install 'sqlalchemy>=2.0.36' compatible with your mlflow version.
    """
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    return str((root / "mlruns").resolve())


def _cv_folds() -> int:
    if os.environ.get("CI") == "true":
        return 3
    return 5


def _param_grid(model_name: str) -> dict[str, list[Any]]:
    if os.environ.get("CI") == "true":
        grids = {
            "logistic_regression": {"classifier__C": [0.1, 1.0]},
            "random_forest": {
                "classifier__max_depth": [8],
                "classifier__n_estimators": [100],
            },
        }
    else:
        grids = {
            "logistic_regression": {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
            "random_forest": {
                "classifier__max_depth": [6, 8, 10, None],
                "classifier__n_estimators": [100, 200],
            },
        }
    return grids[model_name]


def _tune_pipeline(
    model_name: str,
    pipeline: Any,
    x_train: Any,
    y_train: np.ndarray,
) -> tuple[Any, dict[str, Any]]:
    cv = StratifiedKFold(n_splits=_cv_folds(), shuffle=True, random_state=42)
    search = GridSearchCV(
        pipeline,
        param_grid=_param_grid(model_name),
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train)
    best_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best_params


def _evaluate_model(
    name: str,
    pipeline: Any,
    x_train: Any,
    y_train: np.ndarray,
) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=_cv_folds(), shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    metrics = {}
    for metric in scoring:
        test_key = f"test_{metric}"
        mean = float(np.mean(scores[test_key]))
        std = float(np.std(scores[test_key]))
        metrics[f"cv_{metric}_mean"] = mean
        metrics[f"cv_{metric}_std"] = std
    return metrics


def _log_roc_plot(pipeline: Any, x_test: Any, y_test: np.ndarray, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(pipeline, x_test, y_test, ax=ax, name=name)
    ax.set_title("ROC Curve (hold-out)")
    plot_dir = Path(tempfile.mkdtemp())
    plot_path = plot_dir / f"roc_{name}.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    artifact_kw: dict[str, str] = {}
    log_art = inspect.signature(mlflow.log_artifact)
    if "artifact_path" in log_art.parameters:
        artifact_kw["artifact_path"] = "plots"
    elif "dst_path" in log_art.parameters:
        artifact_kw["dst_path"] = "plots"
    mlflow.log_artifact(str(plot_path), **artifact_kw)
    plot_path.unlink(missing_ok=True)
    plot_dir.rmdir()


def _log_confusion_matrix(
    pipeline: Any,
    x_test: Any,
    y_test: np.ndarray,
    name: str,
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(pipeline, x_test, y_test, ax=ax)
    ax.set_title(f"Confusion matrix (hold-out) — {name}")
    plot_dir = Path(tempfile.mkdtemp())
    plot_path = plot_dir / f"confusion_{name}.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    artifact_kw: dict[str, str] = {}
    log_art = inspect.signature(mlflow.log_artifact)
    if "artifact_path" in log_art.parameters:
        artifact_kw["artifact_path"] = "plots"
    elif "dst_path" in log_art.parameters:
        artifact_kw["dst_path"] = "plots"
    mlflow.log_artifact(str(plot_path), **artifact_kw)
    plot_path.unlink(missing_ok=True)
    plot_dir.rmdir()


def _mlflow_input_example(x_train: Any) -> Any:
    """Single float64 row in FEATURE_COLUMNS order for MLflow signature."""
    sample = x_train.iloc[[0]][FEATURE_COLUMNS].copy()
    return sample.astype(np.float64)


def _mlflow_model_signature() -> Any:
    """All-double input schema — avoids MLflow integer-column inference warning."""
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema

    inputs = Schema([ColSpec("double", name) for name in FEATURE_COLUMNS])
    outputs = Schema(
        [
            ColSpec("long", "prediction"),
            ColSpec("double", "risk_probability"),
        ]
    )
    return ModelSignature(inputs=inputs, outputs=outputs)


def _log_sklearn_model(model: Any, x_train: Any) -> None:
    """MLflow 2.x vs 3.x: name, pickle serialization, and model signature."""
    sig = inspect.signature(mlflow.sklearn.log_model)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "signature" in params:
        kwargs["signature"] = _mlflow_model_signature()
        # Do not pass input_example with sklearn on MLflow 3 — it re-infers ints and warns.
    elif "input_example" in params:
        kwargs["input_example"] = _mlflow_input_example(x_train)
    if "name" in params:
        kwargs["name"] = "model"
    else:
        kwargs["artifact_path"] = "model"
    if "serialization_format" in params:
        kwargs["serialization_format"] = "pickle"
    elif "skops_trusted_types" in params:
        kwargs["skops_trusted_types"] = ["numpy.dtype"]
    mlflow.sklearn.log_model(model, **kwargs)


def _holdout_metrics(
    pipeline: Any,
    x_train: Any,
    y_train: np.ndarray,
    x_test: Any,
    y_test: np.ndarray,
) -> dict[str, float]:
    pipeline.fit(x_train, y_train)
    proba = pipeline.predict_proba(x_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    return {
        "holdout_accuracy": float(accuracy_score(y_test, preds)),
        "holdout_precision": float(precision_score(y_test, preds, zero_division=0)),
        "holdout_recall": float(recall_score(y_test, preds, zero_division=0)),
        "holdout_f1": float(f1_score(y_test, preds, zero_division=0)),
        "holdout_roc_auc": float(roc_auc_score(y_test, proba)),
    }


def train_and_select(root: Path | None = None) -> Path:
    warnings.filterwarnings(
        "ignore",
        message=".*Inferred schema contains integer column.*",
        category=UserWarning,
    )
    root = root or Path(__file__).resolve().parent.parent
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri(root)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    df = build_clean_dataset(root=root, download=True)
    x_train, x_test, y_train, y_test = train_test_split_data(df)

    candidates = [
        ("logistic_regression", logistic_regression_pipeline()),
        ("random_forest", random_forest_pipeline()),
    ]

    best_name = ""
    best_auc = -1.0
    best_pipeline: Any = None
    summary: list[dict[str, Any]] = []

    for model_name, pipeline in candidates:
        with mlflow.start_run(run_name=model_name):
            mlflow.set_tag("model_type", model_name)
            mlflow.log_param("cv_folds", _cv_folds())
            mlflow.log_param("random_state", 42)
            mlflow.log_param("tuning", "GridSearchCV")

            tuned, best_params = _tune_pipeline(model_name, pipeline, x_train, y_train)
            for key, value in best_params.items():
                mlflow.log_param(f"best_{key}", value)

            cv_metrics = _evaluate_model(model_name, tuned, x_train, y_train)
            for key, value in cv_metrics.items():
                mlflow.log_metric(key, value)

            fitted = clone(tuned)
            holdout = _holdout_metrics(fitted, x_train, y_train, x_test, y_test)
            for key, value in holdout.items():
                mlflow.log_metric(key, value)

            _log_roc_plot(fitted, x_test, y_test, model_name)
            _log_confusion_matrix(fitted, x_test, y_test, model_name)
            _log_sklearn_model(fitted, x_train)

            auc = cv_metrics["cv_roc_auc_mean"]
            summary.append({"model": model_name, "cv_roc_auc_mean": auc})
            if auc > best_auc:
                best_auc = auc
                best_name = model_name
                best_pipeline = fitted

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / MODEL_FILENAME
    joblib.dump(best_pipeline, out_path)

    meta = {
        "selected_model": best_name,
        "cv_roc_auc_mean": best_auc,
        "candidates": summary,
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    print(f"Selected model: {best_name} (CV ROC-AUC={best_auc:.4f})")
    print(f"Saved pipeline to {out_path}")
    return out_path


def main() -> None:
    train_and_select()


if __name__ == "__main__":
    main()
