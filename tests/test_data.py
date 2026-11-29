from pathlib import Path

import pandas as pd
import pytest

from src.data import clean_transfers, load_csv, load_processed, main, preprocess
from tests.conftest import make_dirty


def test_clean_removes_bad_rows(raw_df: pd.DataFrame) -> None:
    cleaned = clean_transfers(make_dirty(raw_df))
    assert (cleaned["transfer_fee"] > 0).all()
    assert cleaned["market_value_in_eur"].notna().all()
    assert cleaned["transfer_date"].max() <= pd.Timestamp("2026-06-30")
    assert not cleaned.duplicated().any()
    assert cleaned["transfer_date"].is_monotonic_increasing


def test_clean_exact_count(raw_df: pd.DataFrame) -> None:
    # 5 appended rows: 4 are invalid (free, no fee, no value, placeholder date), 1 is a duplicate of the original
    assert len(clean_transfers(make_dirty(raw_df))) == len(raw_df)


def test_clean_missing_columns(raw_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_transfers(raw_df.drop(columns=["player_name"]))


def test_load_csv_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "nope.csv")


def test_preprocess_roundtrip(tmp_path: Path, raw_df: pd.DataFrame) -> None:
    raw = tmp_path / "raw.csv"
    make_dirty(raw_df).to_csv(raw, index=False)
    out = tmp_path / "sub" / "processed.csv"
    cleaned = preprocess(raw, out)
    loaded = load_processed(out)
    assert len(loaded) == len(cleaned)
    assert pd.api.types.is_datetime64_any_dtype(loaded["transfer_date"])


def test_main(tmp_path: Path, raw_df: pd.DataFrame, capsys: pytest.CaptureFixture[str]) -> None:
    raw = tmp_path / "raw.csv"
    raw_df.to_csv(raw, index=False)
    out = tmp_path / "out.csv"
    main(["--raw", str(raw), "--out", str(out)])
    assert out.exists()
    assert "Wrote" in capsys.readouterr().out
