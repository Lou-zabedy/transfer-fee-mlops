"""Pydantic request/response models of the REST API."""
from datetime import date

from pydantic import BaseModel, Field


class TransferInstance(BaseModel):
    """One transfer to price."""

    market_value_in_eur: float = Field(gt=0, examples=[25_000_000])
    from_club_id: int = Field(examples=[418])
    to_club_id: int = Field(examples=[281])
    transfer_date: date = Field(examples=["2025-07-15"])


class PredictRequest(BaseModel):
    """Batch of transfers."""

    instances: list[TransferInstance] = Field(min_length=1)


class PredictResponse(BaseModel):
    """Predicted fees in EUR."""

    request_id: str
    model_version: str
    predicted_fees_eur: list[float]


class TrainRequest(BaseModel):
    """Optional training overrides."""

    max_iter: int = Field(default=200, ge=1, le=5000)
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    max_depth: int | None = Field(default=6, ge=1)
    test_size: float = Field(default=0.2, gt=0, lt=1)
    promote: bool = True


class TrainResponse(BaseModel):
    """Result of a training run."""

    run_id: str
    model_version: str
    promoted: bool
    metrics: dict[str, float]
    n_train: int
    n_test: int
    champion_rmse: float | None


class DriftResponse(BaseModel):
    """Result of a drift check."""

    enough_data: bool
    n_reference: int
    n_current: int
    share_drifted: float
    drift_detected: bool
    column_drift: dict[str, bool]
