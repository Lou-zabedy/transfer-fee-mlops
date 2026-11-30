"""FastAPI application exposing ``/train``, ``/predict`` and drift endpoints."""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from src.config import get_settings
from src.modeling import HyperParams
from src.monitoring import ReferenceMissingError, compute_drift
from src.prediction import ModelNotAvailableError, predict_fees
from src.schemas import DriftResponse, PredictRequest, PredictResponse, TrainRequest, TrainResponse
from src.training import run_training

app = FastAPI(title="Transfer fee MLOps API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/train", response_model=TrainResponse)
def train(request: TrainRequest | None = None) -> TrainResponse:
    """Train a new model, log it to MLflow and promote it if it beats the champion."""
    request = request or TrainRequest()
    params = HyperParams(max_iter=request.max_iter, learning_rate=request.learning_rate, max_depth=request.max_depth)
    try:
        result = run_training(get_settings(), params, request.test_size, request.promote)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return TrainResponse(**result.__dict__)


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Predict transfer fees with the champion model; requests are logged."""
    instances = [{**item.model_dump(), "transfer_date": item.transfer_date.isoformat()} for item in request.instances]
    try:
        result = predict_fees(get_settings(), instances)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return PredictResponse(
        request_id=result.request_id, model_version=result.model_version, predicted_fees_eur=result.predictions
    )


@app.get("/drift", response_model=DriftResponse)
def drift() -> DriftResponse:
    """Run the Evidently drift check on logged requests."""
    try:
        summary = compute_drift(get_settings())
    except ReferenceMissingError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return DriftResponse(
        enough_data=summary.enough_data,
        n_reference=summary.n_reference,
        n_current=summary.n_current,
        share_drifted=summary.share_drifted,
        drift_detected=summary.drift_detected,
        column_drift=summary.column_drift,
    )


@app.get("/drift/report")
def drift_report() -> FileResponse:
    """Return the latest Evidently HTML report."""
    path = get_settings().drift_report_path
    if not path.exists():
        raise HTTPException(status_code=404, detail="No drift report yet; call /drift with enough data")
    return FileResponse(path, media_type="text/html")
