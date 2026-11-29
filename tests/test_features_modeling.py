import numpy as np
import pandas as pd
import pytest

from src.data import clean_transfers
from src.features import FEATURE_COLUMNS, TARGET_COLUMN, engineer_features, from_target, to_target
from src.modeling import HyperParams, build_pipeline, evaluate, time_split


def test_engineer_features_season_logic() -> None:
    df = pd.DataFrame(
        {"market_value_in_eur": [1e6, 2e6], "transfer_date": ["2024-01-15", "2024-08-01"]}
    )
    out = engineer_features(df)
    assert out["season_start"].tolist() == [2023, 2024]
    assert out["month"].tolist() == [1, 8]
    assert out["log_market_value"].iloc[0] == pytest.approx(np.log1p(1e6))


def test_target_roundtrip() -> None:
    fees = pd.Series([1e5, 5e6, 9e7])
    assert from_target(to_target(fees).to_numpy()) == pytest.approx(fees.to_numpy())


def test_time_split_is_chronological(raw_df: pd.DataFrame) -> None:
    data = clean_transfers(raw_df)
    train, test = time_split(data, 0.25)
    assert len(train) + len(test) == len(data)
    assert train["transfer_date"].max() <= test["transfer_date"].min()


@pytest.mark.parametrize("size", [0.0, 1.0, -0.1])
def test_time_split_bad_size(raw_df: pd.DataFrame, size: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        time_split(clean_transfers(raw_df), size)


def test_time_split_too_small() -> None:
    df = pd.DataFrame({"transfer_date": pd.to_datetime(["2020-01-01"])})
    with pytest.raises(ValueError, match="Not enough rows"):
        time_split(df, 0.5)


def test_pipeline_fit_predict_evaluate(raw_df: pd.DataFrame) -> None:
    data = clean_transfers(raw_df)
    train, test = time_split(data, 0.2)
    model = build_pipeline(HyperParams(max_iter=20))
    model.fit(train[FEATURE_COLUMNS], to_target(train[TARGET_COLUMN]))
    metrics = evaluate(model, test)
    assert set(metrics) == {"rmse_log", "r2_log", "mae_eur"}
    assert metrics["rmse_log"] > 0


def test_unseen_club_is_handled(raw_df: pd.DataFrame) -> None:
    data = clean_transfers(raw_df)
    model = build_pipeline(HyperParams(max_iter=10))
    model.fit(data[FEATURE_COLUMNS], to_target(data[TARGET_COLUMN]))
    new = pd.DataFrame(
        {"market_value_in_eur": [1e6], "from_club_id": [99999], "to_club_id": [88888], "transfer_date": ["2025-07-01"]}
    )
    assert np.isfinite(model.predict(new)).all()


def test_hyperparams_as_dict() -> None:
    assert HyperParams(max_iter=5).as_dict()["max_iter"] == 5
