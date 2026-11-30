"""Data drift monitoring with Evidently."""
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from src.config import Settings
from src.features import DRIFT_COLUMNS, engineer_features


class ReferenceMissingError(FileNotFoundError):
    """Raised when no reference data exists (the model was never trained)."""


@dataclass(frozen=True)
class DriftSummary:
    """Machine readable result of a drift check."""

    enough_data: bool
    n_reference: int
    n_current: int
    share_drifted: float
    drift_detected: bool
    column_drift: dict[str, bool] = field(default_factory=dict)
    report_path: str | None = None


def current_frame(settings: Settings) -> pd.DataFrame:
    """Load the logged prediction requests as drift columns (empty if nothing was logged)."""
    path = settings.prediction_log_path
    if not path.exists():
        return pd.DataFrame(columns=DRIFT_COLUMNS)
    log = pd.read_csv(path)
    return engineer_features(log[["market_value_in_eur", "transfer_date"]])[DRIFT_COLUMNS]


def is_column_drifted(method: str, value: float, threshold: float) -> bool:
    """Interpret an Evidently drift score: p-values drift when low, distances when high."""
    if "p_value" in method or "p-value" in method:
        return value < threshold
    return value > threshold


def parse_column_drift(metrics: list[dict[str, Any]]) -> dict[str, bool]:
    """Extract per-column drift flags from Evidently's ``Snapshot.dict()`` metrics."""
    result: dict[str, bool] = {}
    for metric in metrics:
        config: dict[str, Any] = metric.get("config", {})
        if str(config.get("type", "")).endswith("ValueDrift"):
            result[str(config["column"])] = is_column_drifted(
                str(config["method"]), float(metric["value"]), float(config["threshold"])
            )
    return result


def compute_drift(settings: Settings) -> DriftSummary:
    """Compare logged requests with the training reference and write an HTML report."""
    if not settings.reference_path.exists():
        raise ReferenceMissingError("No reference data found; train a model first")
    reference = pd.read_csv(settings.reference_path)[DRIFT_COLUMNS]
    current = current_frame(settings)
    if len(current) < settings.min_drift_rows:
        return DriftSummary(False, len(reference), len(current), 0.0, False)
    definition = DataDefinition(numerical_columns=DRIFT_COLUMNS)
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current.astype(float), data_definition=definition),
        Dataset.from_pandas(reference.astype(float), data_definition=definition),
    )
    settings.drift_report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(settings.drift_report_path))
    column_drift = parse_column_drift(snapshot.dict()["metrics"])
    share = sum(column_drift.values()) / len(column_drift) if column_drift else 0.0
    return DriftSummary(
        True, len(reference), len(current), share, share >= settings.drift_threshold, column_drift,
        str(settings.drift_report_path),
    )
