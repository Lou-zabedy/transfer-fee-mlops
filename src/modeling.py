"""Model construction, splitting and evaluation."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessor, engineer_features, from_target, to_target


@dataclass(frozen=True)
class HyperParams:
    """Hyper-parameters of the gradient boosting model."""

    max_iter: int = 200
    learning_rate: float = 0.1
    max_depth: int | None = 6
    random_state: int = 42

    def as_dict(self) -> dict[str, int | float | None]:
        """Return the parameters as a plain dict (for MLflow logging)."""
        return asdict(self)


def build_pipeline(params: HyperParams) -> Pipeline:
    """Create the full (untrained) pipeline: features -> encoding -> regressor."""
    return Pipeline(
        [
            ("features", FunctionTransformer(engineer_features, validate=False)),
            ("preprocess", build_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=params.max_iter,
                    learning_rate=params.learning_rate,
                    max_depth=params.max_depth,
                    random_state=params.random_state,
                ),
            ),
        ]
    )


def time_split(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: the most recent ``test_size`` share becomes the test set."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    ordered = df.sort_values("transfer_date", kind="stable").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_size))
    if cut < 1 or cut >= len(ordered):
        raise ValueError("Not enough rows to split")
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def evaluate(model: Pipeline, df: pd.DataFrame) -> dict[str, float]:
    """Compute metrics on the log scale (rmse, r2) and in EUR (mae)."""
    y_true = to_target(df[TARGET_COLUMN])
    pred = np.asarray(model.predict(df[FEATURE_COLUMNS]), dtype=float)
    return {
        "rmse_log": float(root_mean_squared_error(y_true, pred)),
        "r2_log": float(r2_score(y_true, pred)),
        "mae_eur": float(mean_absolute_error(df[TARGET_COLUMN], from_target(pred))),
    }
