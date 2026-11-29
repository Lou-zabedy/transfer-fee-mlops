"""MLflow setup, model registry access and champion promotion logic."""
from typing import cast

import mlflow
import pandas as pd
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.sklearn import load_model
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from src.config import Settings
from src.modeling import evaluate

CHAMPION_ALIAS = "champion"


def configure_mlflow(settings: Settings) -> MlflowClient:
    """Point MLflow at the configured tracking server and return a client."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient(tracking_uri=settings.mlflow_tracking_uri)


def ensure_experiment(settings: Settings, name: str) -> str:
    """Create the experiment if needed, make it active and return its id."""
    client = configure_mlflow(settings)
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = client.create_experiment(name, artifact_location=settings.mlflow_artifact_root)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def get_champion(settings: Settings) -> ModelVersion | None:
    """Return the registered version carrying the champion alias, if any."""
    client = configure_mlflow(settings)
    try:
        return client.get_model_version_by_alias(settings.model_name, CHAMPION_ALIAS)
    except MlflowException:
        return None


def load_champion(settings: Settings) -> tuple[Pipeline, str] | None:
    """Load the champion model and its version, or ``None`` if there is no champion."""
    champion = get_champion(settings)
    if champion is None:
        return None
    model = cast(Pipeline, load_model(f"models:/{settings.model_name}@{CHAMPION_ALIAS}"))
    return model, str(champion.version)


def promote_if_better(
    settings: Settings, version: str, candidate_rmse: float, test_df: pd.DataFrame
) -> tuple[bool, float | None]:
    """Promote ``version`` to champion if it beats the current champion on ``test_df``.

    The current champion is re-evaluated on the *same* test data, so the comparison
    stays fair even when the data changed between trainings. Returns
    ``(promoted, champion_rmse)``.
    """
    current = load_champion(settings)
    champion_rmse: float | None = None
    if current is not None:
        champion_rmse = evaluate(current[0], test_df)["rmse_log"]
        if candidate_rmse > champion_rmse:
            return False, champion_rmse
    client = configure_mlflow(settings)
    client.set_registered_model_alias(settings.model_name, CHAMPION_ALIAS, version)
    return True, champion_rmse
