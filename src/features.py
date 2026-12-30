"""Sklearn preprocessing + classifier pipelines."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.constants import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_COLUMNS),
            ("cat", categorical, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def build_model_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def logistic_regression_pipeline(**kwargs: Any) -> Pipeline:
    params = {"max_iter": 1000, "random_state": 42, "class_weight": "balanced"}
    params.update(kwargs)
    return build_model_pipeline(LogisticRegression(**params))


def random_forest_pipeline(**kwargs: Any) -> Pipeline:
    params = {
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_leaf": 2,
        "random_state": 42,
        "class_weight": "balanced",
    }
    params.update(kwargs)
    return build_model_pipeline(RandomForestClassifier(**params))


def input_feature_names() -> list[str]:
    return list(FEATURE_COLUMNS)
