"""Training pipeline: data -> model -> MLflow run -> registry -> optional promotion."""
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.sklearn import SERIALIZATION_FORMAT_CLOUDPICKLE, log_model

from src.config import Settings
from src.data import load_processed, preprocess
from src.features import DRIFT_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, engineer_features, to_target
from src.modeling import HyperParams, build_pipeline, evaluate, time_split
from src.registry import ensure_experiment, promote_if_better


@dataclass(frozen=True)
class TrainResult:
    """Outcome of one training run."""

    run_id: str
    model_version: str
    metrics: dict[str, float]
    promoted: bool
    n_train: int
    n_test: int
    champion_rmse: float | None


def load_training_data(settings: Settings) -> pd.DataFrame:
    """Load the processed dataset, building it from the raw file when missing."""
    if not settings.processed_data_path.exists():
        preprocess(settings.raw_data_path, settings.processed_data_path)
    return load_processed(settings.processed_data_path)


def reference_frame(train_df: pd.DataFrame) -> pd.DataFrame:
    """Drift-relevant feature columns of the training data (Evidently reference)."""
    return engineer_features(train_df[FEATURE_COLUMNS])[DRIFT_COLUMNS]


def run_training(
    settings: Settings,
    params: HyperParams | None = None,
    test_size: float = 0.2,
    promote: bool = True,
) -> TrainResult:
    """Train, log everything to MLflow, register the model and promote it if better."""
    params = params or HyperParams()
    data = load_training_data(settings)
    train_df, test_df = time_split(data, test_size)
    model = build_pipeline(params)
    model.fit(train_df[FEATURE_COLUMNS], to_target(train_df[TARGET_COLUMN]))
    metrics = evaluate(model, test_df)

    ensure_experiment(settings, settings.train_experiment)
    with mlflow.start_run() as run:
        mlflow.log_params(params.as_dict())
        mlflow.log_params({"test_size": test_size, "n_train": len(train_df), "n_test": len(test_df)})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        signature = infer_signature(train_df[FEATURE_COLUMNS], model.predict(train_df[FEATURE_COLUMNS]))
        # cloudpickle instead of the skops default: we only load models that this service itself produced,
        # and skops refuses HistGradientBoosting trees and our custom feature function as "untrusted".
        info = log_model(
            model, name="model", signature=signature, serialization_format=SERIALIZATION_FORMAT_CLOUDPICKLE
        )
        version = mlflow.register_model(info.model_uri, settings.model_name)
        reference = reference_frame(train_df)
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = Path(tmp) / "reference.csv"
            reference.to_csv(ref_path, index=False)
            mlflow.log_artifact(str(ref_path), "data")
            (Path(tmp) / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(Path(tmp) / "metrics.json"), "evaluation")
        promoted, champion_rmse = (False, None)
        if promote:
            promoted, champion_rmse = promote_if_better(settings, str(version.version), metrics["rmse_log"], test_df)
        mlflow.set_tags({"promoted": str(promoted), "model_version": str(version.version)})
        if promoted:
            settings.reference_path.parent.mkdir(parents=True, exist_ok=True)
            reference.to_csv(settings.reference_path, index=False)
        return TrainResult(
            run_id=run.info.run_id,
            model_version=str(version.version),
            metrics=metrics,
            promoted=promoted,
            n_train=len(train_df),
            n_test=len(test_df),
            champion_rmse=champion_rmse,
        )
