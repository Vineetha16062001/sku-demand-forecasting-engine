"""Types for the demand-forecasting pipeline."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class ModelName(StrEnum):
    NAIVE_LAST7 = "naive_last7"
    SEASONAL_NAIVE = "seasonal_naive"
    EWMA_4WK = "ewma_4wk"
    XGBOOST_DIRECT = "xgboost_direct"
    PROPHET_DECOMP = "prophet_decomp"


class DatasetSpec(BaseModel):
    n_skus: int = Field(default=2_330, ge=2)
    n_days: int = Field(default=365, ge=2)
    n_stores: int = Field(default=12, ge=1)
    promo_rate: float = Field(default=0.07, ge=0, le=1)
    seed: int = 17


class HorizonResult(BaseModel):
    model: ModelName
    horizon_days: int
    n_predictions: int
    mape: float = Field(..., ge=0)
    wape: float = Field(..., ge=0)
    smape: float = Field(..., ge=0)
    coverage_80: float = Field(..., ge=0, le=1, description="empirical coverage of an 80% PI")
    fit_seconds: float = Field(..., ge=0)
    predict_seconds: float = Field(..., ge=0)
