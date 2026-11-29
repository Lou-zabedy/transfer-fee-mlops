"""Central configuration, read from environment variables at call time."""
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CUTOFF_DATE = "2026-06-30"  # end of the 25/26 season; later dates are contract-end placeholders


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the whole application."""

    mlflow_tracking_uri: str
    mlflow_artifact_root: str | None
    raw_data_path: Path
    processed_data_path: Path
    reference_path: Path
    prediction_log_path: Path
    drift_report_path: Path
    model_name: str
    train_experiment: str
    predict_experiment: str
    drift_threshold: float
    min_drift_rows: int


def get_settings() -> Settings:
    """Build :class:`Settings` from the current environment."""
    data_dir = Path(os.environ.get("DATA_DIR", str(PROJECT_ROOT / "data")))
    return Settings(
        mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"),
        mlflow_artifact_root=os.environ.get("MLFLOW_ARTIFACT_ROOT") or None,
        raw_data_path=Path(os.environ.get("RAW_DATA_PATH", str(data_dir / "raw" / "transfers.csv"))),
        processed_data_path=Path(
            os.environ.get("PROCESSED_DATA_PATH", str(data_dir / "processed" / "transfers_processed.csv"))
        ),
        reference_path=Path(os.environ.get("REFERENCE_PATH", str(data_dir / "reference" / "reference.csv"))),
        prediction_log_path=Path(
            os.environ.get("PREDICTION_LOG_PATH", str(data_dir / "logs" / "predictions.csv"))
        ),
        drift_report_path=Path(os.environ.get("DRIFT_REPORT_PATH", str(data_dir / "logs" / "drift_report.html"))),
        model_name=os.environ.get("MODEL_NAME", "transfer-fee-model"),
        train_experiment=os.environ.get("TRAIN_EXPERIMENT", "transfer-fee-train"),
        predict_experiment=os.environ.get("PREDICT_EXPERIMENT", "transfer-fee-predict"),
        drift_threshold=float(os.environ.get("DRIFT_THRESHOLD", "0.5")),
        min_drift_rows=int(os.environ.get("MIN_DRIFT_ROWS", "30")),
    )
