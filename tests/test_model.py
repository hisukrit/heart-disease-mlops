"""Tests for training pipelines and inference."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.data_processing import clean_heart_data, train_test_split_data
from src.features import logistic_regression_pipeline, random_forest_pipeline
from src.inference import load_pipeline, predict, predict_from_array


@pytest.fixture
def tiny_df() -> pd.DataFrame:
    rows = []
    for i in range(40):
        rows.append(
            {
                "age": 40 + i,
                "sex": i % 2,
                "cp": (i % 4) + 1,
                "trestbps": 120 + (i % 10),
                "chol": 200 + i,
                "fbs": i % 2,
                "restecg": i % 3,
                "thalach": 140 + (i % 20),
                "exang": i % 2,
                "oldpeak": round(i % 5 * 0.5, 1),
                "slope": (i % 3) + 1,
                "ca": i % 4,
                "thal": 3 if i % 2 == 0 else 7,
                "num": 1 if i % 3 == 0 else 0,
            }
        )
    return clean_heart_data(pd.DataFrame(rows))


def test_logistic_pipeline_fits_and_predicts(tiny_df: pd.DataFrame) -> None:
    x_train, _, y_train, _ = train_test_split_data(tiny_df, test_size=0.25)
    pipe = logistic_regression_pipeline()
    pipe.fit(x_train, y_train)
    preds = pipe.predict(x_train)
    assert preds.shape[0] == len(y_train)


def test_random_forest_pipeline_fits(tiny_df: pd.DataFrame) -> None:
    x_train, _, y_train, _ = train_test_split_data(tiny_df, test_size=0.25)
    pipe = random_forest_pipeline(n_estimators=20, max_depth=3)
    pipe.fit(x_train, y_train)
    proba = pipe.predict_proba(x_train)
    assert proba.shape == (len(y_train), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_api_shape(tiny_df: pd.DataFrame) -> None:
    x_train, _, y_train, _ = train_test_split_data(tiny_df, test_size=0.25)
    pipe = logistic_regression_pipeline()
    pipe.fit(x_train, y_train)
    sample = x_train.iloc[0].to_dict()
    out = predict(pipe, sample)[0]
    assert out["prediction"] in (0, 1)
    assert 0.0 <= out["confidence"] <= 1.0
    assert 0.0 <= out["risk_probability"] <= 1.0


def test_saved_model_if_present() -> None:
    model_file = Path(__file__).resolve().parent.parent / "models" / "heart_pipeline.joblib"
    if not model_file.exists():
        pytest.skip("Trained model not present; run python -m src.train")
    pipe = load_pipeline(model_file)
    frame = pd.DataFrame(
        [
            {
                "age": 57,
                "sex": 1,
                "cp": 2,
                "trestbps": 140,
                "chol": 240,
                "fbs": 0,
                "restecg": 0,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 1.2,
                "slope": 2,
                "ca": 0,
                "thal": 3,
            }
        ]
    )
    labels = predict_from_array(pipe, frame.values)
    assert labels.shape == (1,)
