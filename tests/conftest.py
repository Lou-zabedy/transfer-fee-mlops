"""Shared fixtures: synthetic data and isolated MLflow/data settings."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Settings, get_settings


def make_raw(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Synthetic raw dataset with the same schema (and the same quirks) as transfers.csv."""
    rng = np.random.default_rng(seed)
    value = rng.lognormal(mean=14, sigma=1, size=n)
    dates = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 365 * 9, size=n), unit="D")
    df = pd.DataFrame(
        {
            "player_id": np.arange(n),
            "transfer_date": dates.strftime("%Y-%m-%d"),
            "from_club_id": rng.integers(1, 30, size=n),
            "to_club_id": rng.integers(1, 30, size=n),
            "from_club_name": "A",
            "to_club_name": "B",
            "transfer_fee": value * rng.uniform(0.5, 1.5, size=n),
            "market_value_in_eur": value,
            "player_name": "Player",
        }
    )
    return df


def make_dirty(clean: pd.DataFrame) -> pd.DataFrame:
    """Append rows the cleaning step must remove."""
    extra = clean.head(5).copy()
    extra.loc[extra.index[0], "transfer_fee"] = 0.0  # free transfer
    extra.loc[extra.index[1], "transfer_fee"] = np.nan  # unknown fee
    extra.loc[extra.index[2], "market_value_in_eur"] = np.nan  # unknown value
    extra.loc[extra.index[3], "transfer_date"] = "2030-06-30"  # placeholder date
    return pd.concat([clean, extra, clean.head(2)], ignore_index=True)  # last 2 rows are duplicates


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_df: pd.DataFrame) -> Settings:
    """Settings pointing at a temporary MLflow sqlite store and data directory."""
    raw_path = tmp_path / "raw" / "transfers.csv"
    raw_path.parent.mkdir()
    raw_df.to_csv(raw_path, index=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MIN_DRIFT_ROWS", "20")
    return get_settings()
