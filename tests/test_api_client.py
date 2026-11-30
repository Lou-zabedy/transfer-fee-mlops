"""API and client tests."""
from typing import Any

import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from src import client
from src.api import app
from src.config import Settings

SAMPLE = {"market_value_in_eur": 5_000_000, "from_club_id": 3, "to_club_id": 7, "transfer_date": "2024-07-01"}


@pytest.fixture
def api() -> TestClient:
    return TestClient(app)


def test_health(api: TestClient) -> None:
    assert api.get("/health").json() == {"status": "ok"}


def test_predict_without_model_is_503(settings: Settings, api: TestClient) -> None:
    assert api.post("/predict", json={"instances": [SAMPLE]}).status_code == 503


def test_train_then_predict_then_drift(settings: Settings, api: TestClient) -> None:
    trained = api.post("/train", json={"max_iter": 10})
    assert trained.status_code == 200 and trained.json()["promoted"] is True
    assert api.post("/train").status_code == 200  # body is optional
    predicted = api.post("/predict", json={"instances": [SAMPLE] * 25})
    assert predicted.status_code == 200
    body = predicted.json()
    assert len(body["predicted_fees_eur"]) == 25 and body["model_version"]
    drift = api.get("/drift")
    assert drift.status_code == 200 and drift.json()["enough_data"] is True
    assert api.get("/drift/report").status_code == 200


def test_train_validation_and_errors(settings: Settings, api: TestClient) -> None:
    assert api.post("/train", json={"test_size": 5}).status_code == 422
    settings.raw_data_path.unlink()
    assert api.post("/train", json={}).status_code == 404


def test_train_value_error_is_422(settings: Settings, api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise ValueError("bad split")

    monkeypatch.setattr("src.api.run_training", boom)
    response = api.post("/train", json={})
    assert response.status_code == 422 and "bad split" in response.json()["detail"]


def test_predict_validation(settings: Settings, api: TestClient) -> None:
    assert api.post("/predict", json={"instances": []}).status_code == 422
    assert api.post("/predict", json={"instances": [{**SAMPLE, "market_value_in_eur": -1}]}).status_code == 422


def test_drift_endpoints_without_data(settings: Settings, api: TestClient) -> None:
    assert api.get("/drift").status_code == 404
    assert api.get("/drift/report").status_code == 404


class FakeResponse:
    def __init__(self, payload: dict[str, Any], text: str = "") -> None:
        self.payload, self.text = payload, text

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


def test_client_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_request(method: str, url: str, **kwargs: Any) -> FakeResponse:
        calls.append((method, url))
        return FakeResponse({"ok": True}, text="<html></html>")

    monkeypatch.setattr(requests, "request", fake_request)
    assert client.train("http://x/", max_iter=5) == {"ok": True}
    assert client.predict("http://x", [SAMPLE]) == {"ok": True}
    assert client.drift("http://x") == {"ok": True}
    assert client.drift_report_html("http://x") == "<html></html>"
    assert calls[0] == ("POST", "http://x/train")
    assert [m for m, _ in calls] == ["POST", "POST", "GET", "GET"]


def test_wait_for_api(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"n": 0}

    def flaky(method: str, url: str, **kwargs: Any) -> FakeResponse:
        state["n"] += 1
        if state["n"] < 3:
            raise requests.ConnectionError("down")
        return FakeResponse({})

    monkeypatch.setattr(requests, "request", flaky)
    assert client.wait_for_api("http://x", attempts=5, delay=0)
    state["n"] = -100
    assert not client.wait_for_api("http://x", attempts=2, delay=0)


def test_main_bootstrap_and_failure(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(client, "wait_for_api", lambda url: True)
    monkeypatch.setattr(client, "train", lambda url: {"trained": True})
    assert client.main(["bootstrap", "--url", "http://x"]) == 0
    assert "trained" in capsys.readouterr().out
    assert client.main(["wait"]) == 0
    monkeypatch.setattr(client, "wait_for_api", lambda url: False)
    assert client.main(["wait"]) == 1


def test_make_demo_requests() -> None:
    df = pd.DataFrame(
        {
            "market_value_in_eur": [1e6] * 50,
            "from_club_id": [1] * 50,
            "to_club_id": [2] * 50,
            "transfer_date": pd.date_range("2020-01-01", periods=50),
        }
    )
    normal = client.make_demo_requests(df, 10, drifted=False)
    shifted = client.make_demo_requests(df, 10, drifted=True)
    assert len(normal) == len(shifted) == 10
    assert normal[0]["market_value_in_eur"] == 1e6 and shifted[0]["market_value_in_eur"] == 3e6
    assert len(client.make_demo_requests(df.head(3), 8, drifted=False)) == 8
