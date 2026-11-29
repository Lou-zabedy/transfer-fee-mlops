"""Feature engineering and the sklearn preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder

FEATURE_COLUMNS = ["market_value_in_eur", "from_club_id", "to_club_id", "transfer_date"]
CLUB_COLUMNS = ["from_club_id", "to_club_id"]
NUMERIC_COLUMNS = ["log_market_value", "season_start", "month"]
DRIFT_COLUMNS = ["market_value_in_eur", "season_start", "month"]
TARGET_COLUMN = "transfer_fee"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``log_market_value``, ``season_start`` and ``month`` to the raw features."""
    out = df.copy()
    dates = pd.to_datetime(out["transfer_date"])
    out["month"] = dates.dt.month
    out["season_start"] = dates.dt.year - (dates.dt.month < 7).astype(int)
    out["log_market_value"] = np.log1p(out["market_value_in_eur"].astype(float))
    return out


def build_preprocessor() -> ColumnTransformer:
    """Target-encode the high-cardinality club ids and pass numerics through."""
    # the sklearn stubs wrongly type random_state as str, the runtime accepts int
    encoder = TargetEncoder(target_type="continuous", random_state=42)  # pyright: ignore[reportArgumentType]
    return ColumnTransformer([("clubs", encoder, CLUB_COLUMNS), ("numeric", "passthrough", NUMERIC_COLUMNS)])


def to_target(fees: pd.Series) -> pd.Series:
    """Transform fees to the log scale used for training."""
    return pd.Series(np.log1p(fees.astype(float)), index=fees.index)


def from_target(values: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_target`."""
    return np.expm1(values)
