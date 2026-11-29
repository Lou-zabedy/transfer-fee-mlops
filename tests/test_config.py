from pathlib import Path

import pytest

from src.config import get_settings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("DATA_DIR", "MLFLOW_TRACKING_URI", "MLFLOW_ARTIFACT_ROOT", "MODEL_NAME", "DRIFT_THRESHOLD"):
        monkeypatch.delenv(key, raising=False)
    settings = get_settings()
    assert settings.model_name == "transfer-fee-model"
    assert settings.mlflow_tracking_uri.startswith("sqlite:///")
    assert settings.mlflow_artifact_root is None
    assert settings.drift_threshold == 0.5


def test_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRIFT_THRESHOLD", "0.9")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", "/x")
    settings = get_settings()
    assert settings.processed_data_path.parent.parent == tmp_path
    assert settings.drift_threshold == 0.9
    assert settings.mlflow_artifact_root == "/x"
