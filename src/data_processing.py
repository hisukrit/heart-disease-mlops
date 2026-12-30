"""Load, clean, and persist the Cleveland heart disease dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import (
    CLEVELAND_URL,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

RAW_COLUMNS = [*FEATURE_COLUMNS, "num"]


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def raw_data_path(root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "raw" / "processed.cleveland.data"


def processed_data_path(root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "processed" / "heart_clean.csv"


def load_raw_cleveland(path: Path) -> pd.DataFrame:
    """Load the Cleveland `.data` file (comma-separated, `?` for missing)."""
    df = pd.read_csv(
        path,
        header=None,
        names=RAW_COLUMNS,
        na_values="?",
    )
    return df


def clean_heart_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values and derive binary target.

    Target: 0 = no disease, 1 = presence of disease (original `num` > 0).
    """
    work = df.copy()
    for col in FEATURE_COLUMNS:
        if col in {"sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}:
            mode_val = work[col].mode(dropna=True)
            fill = mode_val.iloc[0] if len(mode_val) else 0
            work[col] = work[col].fillna(fill)
        else:
            work[col] = work[col].fillna(work[col].median())

    work[TARGET_COLUMN] = (work["num"] > 0).astype(int)
    work = work.drop(columns=["num"])
    for col in FEATURE_COLUMNS:
        work[col] = work[col].astype(float)
    work[TARGET_COLUMN] = work[TARGET_COLUMN].astype(int)
    return work


def download_cleveland_dataset(
    destination: Path | None = None,
    url: str = CLEVELAND_URL,
) -> Path:
    """Download raw Cleveland data if not already present."""
    dest = destination or raw_data_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    import urllib.request

    urllib.request.urlretrieve(url, dest)
    return dest


def build_clean_dataset(
    root: Path | None = None,
    download: bool = True,
) -> pd.DataFrame:
    root = root or project_root()
    raw_path = raw_data_path(root)
    if download or not raw_path.exists():
        download_cleveland_dataset(raw_path)
    df = load_raw_cleveland(raw_path)
    cleaned = clean_heart_data(df)
    out = processed_data_path(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out, index=False)
    return cleaned


def train_test_split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].values
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return x_train, x_test, y_train, y_test
