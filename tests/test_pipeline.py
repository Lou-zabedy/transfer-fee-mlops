"""Integration tests: training, registry, prediction logging and drift monitoring."""
import json
from typing import Any

import mlflow
import pandas as pd
import pytest

from src.client import make_demo_requests
from src.config import Settings
from src.data import clean_transfers, load_processed
from src.modeling import HyperParams
from src.monitoring import ReferenceMissingError, compute_drift, current_frame, is_column_drifted
from src.prediction import ModelNotAvailableError, predict_fees
from src.registry import get_champion, load_champion
from src.training import load_training_data, run_training

FAST = HyperParams(max_iter=15)


def test_training_logs_to_mlflow_and_promotes(settings: Settings) -> None:
    result = run_training(settings, FAST)
    assert result.promoted and result.champion_rmse is None
    assert result.n_train + result.n_test == len(clean_transfers(pd.read_csv(settings.raw_data_path)))
    run = mlflow.get_run(result.run_id)
    assert run.data.params["max_iter"] == "15"
    assert run.data.metrics["test_rmse_log"] == pytest.approx(result.metrics["rmse_log"])
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(result.run_id)}
    assert {"data", "evaluation"} <= artifacts  # the model itself is an MLflow 3 "logged model"
    champion = get_champion(settings)
    assert champion is not None and str(champion.version) == result.model_version
    assert settings.reference_path.exists()


def test_second_run_compared_with_champion(settings: Settings) -> None:
    first = run_training(settings, FAST)
    better = run_training(settings, HyperParams(max_iter=15))  # identical -> tie -> promoted
    assert better.promoted and better.champion_rmse == pytest.approx(first.metrics["rmse_log"])
    worse = run_training(settings, HyperParams(max_iter=1, learning_rate=0.01))
    assert not worse.promoted
    champion = get_champion(settings)
    assert champion is not None and str(champion.version) == better.model_version


def test_promote_false_leaves_registry_untouched(settings: Settings) -> None:
    result = run_training(settings, FAST, promote=False)
    assert not result.promoted
    assert get_champion(settings) is None
    assert load_champion(settings) is None
    assert not settings.reference_path.exists()


def test_load_training_data_builds_processed(settings: Settings) -> None:
    assert not settings.processed_data_path.exists()
    df = load_training_data(settings)
    assert settings.processed_data_path.exists() and len(df) > 0


def test_predict_requires_champion(settings: Settings) -> None:
    with pytest.raises(ModelNotAvailableError):
        predict_fees(settings, [{"market_value_in_eur": 1e6, "from_club_id": 1, "to_club_id": 2,
                                 "transfer_date": "2025-07-01"}])


def test_predict_rejects_empty(settings: Settings) -> None:
    with pytest.raises(ValueError, match="At least one"):
        predict_fees(settings, [])


def test_predict_logs_request_and_artifacts(settings: Settings) -> None:
    run_training(settings, FAST)
    data = load_processed(settings.processed_data_path)
    instances = make_demo_requests(data, 5, drifted=False)
    result = predict_fees(settings, instances)
    assert len(result.predictions) == 5 and all(p > 0 for p in result.predictions)
    log = pd.read_csv(settings.prediction_log_path)
    assert len(log) == 5 and set(log["request_id"]) == {result.request_id}
    predict_fees(settings, instances)  # appends, header written once
    assert len(pd.read_csv(settings.prediction_log_path)) == 10
    experiment = mlflow.get_experiment_by_name(settings.predict_experiment)
    assert experiment is not None
    runs = mlflow.search_runs([experiment.experiment_id])
    assert len(runs) == 2
    run_id = str(runs.iloc[0]["run_id"])
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="request_response.json")
    payload: dict[str, Any] = json.loads(open(path, encoding="utf-8").read())
    assert len(payload["request"]) == 5 and len(payload["response"]["predictions"]) == 5


def test_drift_requires_reference(settings: Settings) -> None:
    with pytest.raises(ReferenceMissingError):
        compute_drift(settings)


def test_drift_not_enough_data(settings: Settings) -> None:
    run_training(settings, FAST)
    summary = compute_drift(settings)
    assert not summary.enough_data and not summary.drift_detected and summary.n_current == 0
    assert current_frame(settings).empty


def test_drift_detected_only_for_shifted_traffic(settings: Settings) -> None:
    run_training(settings, FAST)
    data = load_processed(settings.processed_data_path)
    predict_fees(settings, make_demo_requests(data, 60, drifted=False, seed=1))
    calm = compute_drift(settings)
    assert calm.enough_data and not calm.drift_detected
    predict_fees(settings, make_demo_requests(data, 300, drifted=True, seed=2))
    shifted = compute_drift(settings)
    assert shifted.drift_detected and shifted.column_drift["market_value_in_eur"]
    assert settings.drift_report_path.read_text(encoding="utf-8").lower().count("<html") >= 1


def test_is_column_drifted() -> None:
    assert is_column_drifted("K-S p_value", 0.01, 0.05)
    assert not is_column_drifted("K-S p_value", 0.5, 0.05)
    assert is_column_drifted("Wasserstein distance (normed)", 0.3, 0.1)
    assert not is_column_drifted("Wasserstein distance (normed)", 0.01, 0.1)
