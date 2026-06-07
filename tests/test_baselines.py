"""Baseline forecaster tests."""

from __future__ import annotations

from sdf.data.generate import generate_panel
from sdf.models.baselines import ewma_4wk, naive_last7, seasonal_naive
from sdf.types import DatasetSpec, ModelName


def test_naive_last7_returns_result() -> None:
    df = generate_panel(DatasetSpec(n_skus=80, n_days=120))
    r = naive_last7(df, horizon=7)
    assert r.model == ModelName.NAIVE_LAST7
    assert r.n_predictions > 0
    assert r.mape >= 0
    assert 0 <= r.coverage_80 <= 1


def test_seasonal_naive_runs() -> None:
    df = generate_panel(DatasetSpec(n_skus=80, n_days=120))
    r = seasonal_naive(df, horizon=14)
    assert r.model == ModelName.SEASONAL_NAIVE


def test_ewma_4wk_runs() -> None:
    df = generate_panel(DatasetSpec(n_skus=80, n_days=120))
    r = ewma_4wk(df, horizon=7)
    assert r.model == ModelName.EWMA_4WK
