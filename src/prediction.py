"""Prediction service logic with request/prediction logging."""
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.config import Settings
from src.features import FEATURE_COLUMNS, from_target
from src.registry import ensure_experiment, load_champion


class ModelNotAvailableError(RuntimeError):
    """Raised when no champion model has been trained/registered yet."""


@dataclass(frozen=True)
class PredictionResult:
    """Predictions for one request."""

    request_id: str
    predictions: list[float]
    model_version: str


def append_prediction_log(
    path: Path, request_id: str, features: pd.DataFrame, fees: np.ndarray, model_version: str
) -> None:
    """Append incoming requests and their predictions to the CSV log (Evidently input)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    log = features[FEATURE_COLUMNS].copy()
    log.insert(0, "timestamp", datetime.now(timezone.utc).isoformat())
    log.insert(0, "request_id", request_id)
    log["predicted_fee"] = fees
    log["model_version"] = model_version
    log.to_csv(path, mode="a", header=not path.exists(), index=False)


def log_prediction_run(
    settings: Settings, result: PredictionResult, request_payload: list[dict[str, Any]]
) -> None:
    """Record the request as an MLflow run with the request/response as artifact."""
    ensure_experiment(settings, settings.predict_experiment)
    with mlflow.start_run(run_name=result.request_id):
        mlflow.log_params({"model_version": result.model_version, "n_instances": len(request_payload)})
        mlflow.log_metric("mean_predicted_fee", float(np.mean(result.predictions)))
        mlflow.log_dict(
            {"request": request_payload, "response": {"predictions": result.predictions}},
            "request_response.json",
        )


def predict_fees(settings: Settings, instances: list[dict[str, Any]]) -> PredictionResult:
    """Predict transfer fees (EUR) with the champion model and log the interaction."""
    if not instances:
        raise ValueError("At least one instance is required")
    loaded = load_champion(settings)
    if loaded is None:
        raise ModelNotAvailableError("No champion model available; call /train first")
    model, version = loaded
    features = pd.DataFrame(instances)[FEATURE_COLUMNS]
    features["transfer_date"] = pd.to_datetime(features["transfer_date"])
    fees = from_target(np.asarray(model.predict(features), dtype=float))
    result = PredictionResult(str(uuid.uuid4()), [float(f) for f in fees], version)
    append_prediction_log(settings.prediction_log_path, result.request_id, features, fees, version)
    payload = [{k: str(v) for k, v in row.items()} for row in instances]
    log_prediction_run(settings, result, payload)
    return result
