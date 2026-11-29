"""Loading and cleaning of the raw transfers dataset."""
import argparse
from pathlib import Path

import pandas as pd

from src.config import CUTOFF_DATE, get_settings

REQUIRED_COLUMNS = [
    "player_id",
    "transfer_date",
    "from_club_id",
    "to_club_id",
    "from_club_name",
    "to_club_name",
    "transfer_fee",
    "market_value_in_eur",
    "player_name",
]


def load_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file, raising a clear error if it does not exist."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def clean_transfers(df: pd.DataFrame, cutoff: str = CUTOFF_DATE) -> pd.DataFrame:
    """Keep real, paid transfers with a known market value.

    Rules: drop duplicates, drop transfers dated after ``cutoff`` (placeholders),
    keep only ``transfer_fee > 0`` and a known positive ``market_value_in_eur``.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = df[REQUIRED_COLUMNS].copy()
    out["transfer_date"] = pd.to_datetime(out["transfer_date"], errors="coerce")
    out = out.dropna(subset=["transfer_date", "transfer_fee", "market_value_in_eur"])
    out = out[out["transfer_date"] <= pd.Timestamp(cutoff)]
    out = out[(out["transfer_fee"] > 0) & (out["market_value_in_eur"] > 0)]
    out = out.drop_duplicates()
    out = out.sort_values("transfer_date", kind="stable").reset_index(drop=True)
    return out.astype({"player_id": "int64", "from_club_id": "int64", "to_club_id": "int64"})


def load_processed(path: Path) -> pd.DataFrame:
    """Load the processed dataset with a parsed date column."""
    df = load_csv(path)
    df["transfer_date"] = pd.to_datetime(df["transfer_date"])
    return df


def preprocess(raw_path: Path, processed_path: Path) -> pd.DataFrame:
    """Clean the raw file and store the result."""
    cleaned = clean_transfers(load_csv(raw_path))
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed_path, index=False)
    return cleaned


def main(argv: list[str] | None = None) -> None:
    """Command line entry point: ``python -m src.data``."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Preprocess the transfers dataset")
    parser.add_argument("--raw", type=Path, default=settings.raw_data_path)
    parser.add_argument("--out", type=Path, default=settings.processed_data_path)
    args = parser.parse_args(argv)
    result = preprocess(args.raw, args.out)
    print(f"Wrote {len(result)} rows to {args.out}")


if __name__ == "__main__":  # pragma: no cover - module entry guard only; main() itself is tested
    main()
