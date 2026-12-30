"""Tests for dataset loading and cleaning."""

from pathlib import Path

import pandas as pd
import pytest
from src.constants import FEATURE_COLUMNS, TARGET_COLUMN
from src.data_processing import (
    build_clean_dataset,
    clean_heart_data,
    load_raw_cleveland,
    raw_data_path,
)


@pytest.fixture
def sample_raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [63, 41, 59],
            "sex": [1, 0, 1],
            "cp": [1, 2, 3],
            "trestbps": [145, 130, 150],
            "chol": [233, 204, 210],
            "fbs": [1, 0, 0],
            "restecg": [0, 0, 1],
            "thalach": [150, 172, 160],
            "exang": [0, 0, 0],
            "oldpeak": [2.3, 0.0, 1.5],
            "slope": [0, 1, 2],
            "ca": [0, 0, 2],
            "thal": [6, 3, 7],
            "num": [0, 1, 2],
        }
    )


def test_clean_heart_data_binary_target(sample_raw_frame: pd.DataFrame) -> None:
    cleaned = clean_heart_data(sample_raw_frame)
    assert TARGET_COLUMN in cleaned.columns
    assert set(cleaned[TARGET_COLUMN].unique()).issubset({0, 1})
    assert cleaned.loc[0, TARGET_COLUMN] == 0
    assert cleaned.loc[1, TARGET_COLUMN] == 1
    assert "num" not in cleaned.columns
    assert cleaned[FEATURE_COLUMNS].notna().all().all()


def test_build_clean_dataset_from_real_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "proj"
    raw = root / "data" / "raw" / "processed.cleveland.data"
    raw.parent.mkdir(parents=True)
    real_raw = raw_data_path()
    if not real_raw.exists():
        build_clean_dataset(root=root, download=True)
    else:
        raw.write_text(real_raw.read_text(encoding="utf-8"), encoding="utf-8")
        build_clean_dataset(root=root, download=False)

    proc = root / "data" / "processed" / "heart_clean.csv"
    assert proc.exists()
    df = pd.read_csv(proc)
    assert len(df) == 303
    assert TARGET_COLUMN in df.columns


def test_load_raw_handles_missing_marker(tmp_path: Path) -> None:
    path = tmp_path / "sample.data"
    path.write_text("63,1,1,145,233,1,0,150,0,2.3,0,0,?,0\n", encoding="utf-8")
    df = load_raw_cleveland(path)
    assert pd.isna(df.loc[0, "thal"])
