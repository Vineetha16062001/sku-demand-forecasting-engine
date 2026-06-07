"""Baseline forecasters: naive last-7, seasonal naive, EWMA-4wk."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from sdf.types import HorizonResult, ModelName


def _split_panel(df: pd.DataFrame, holdout_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["sku_id", "ds"])
    max_ds = df["ds"].max()
    cutoff = max_ds - pd.Timedelta(days=holdout_days)
    return df[df["ds"] <= cutoff].copy(), df[df["ds"] > cutoff].copy()


def naive_last7(df: pd.DataFrame, horizon: int) -> HorizonResult:
    return _eval_baseline(df, horizon, kind=ModelName.NAIVE_LAST7)


def seasonal_naive(df: pd.DataFrame, horizon: int) -> HorizonResult:
    return _eval_baseline(df, horizon, kind=ModelName.SEASONAL_NAIVE)


def ewma_4wk(df: pd.DataFrame, horizon: int) -> HorizonResult:
    return _eval_baseline(df, horizon, kind=ModelName.EWMA_4WK)


def _eval_baseline(df: pd.DataFrame, horizon: int, kind: ModelName) -> HorizonResult:
    t0 = time.perf_counter()
    train, holdout = _split_panel(df, holdout_days=horizon)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    if kind == ModelName.NAIVE_LAST7:
        # Predict each holdout day as the mean of the SKU's last 7 train days
        last7 = train.groupby("sku_id").tail(7).groupby("sku_id")["y"].mean()
        preds = holdout["sku_id"].map(last7).astype("float32")
    elif kind == ModelName.SEASONAL_NAIVE:
        # Predict each holdout day as that DOW's last appearance in the train set
        train_by_dow = train.groupby(["sku_id", "dow"])["y"].mean()
        idx = holdout.set_index(["sku_id", "dow"]).index
        pred_arr = [train_by_dow.get(key, train["y"].mean()) for key in idx]
        preds = pd.Series(pred_arr, index=holdout.index).astype("float32")
    else:  # EWMA
        ewma = (
            train.sort_values(["sku_id", "ds"])
            .groupby("sku_id")["y"]
            .apply(lambda s: s.ewm(span=28, min_periods=1).mean().iloc[-1])
        )
        preds = holdout["sku_id"].map(ewma).astype("float32")
    pred_s = time.perf_counter() - t1
    y_true = holdout["y"].to_numpy().astype("float32")
    y_pred = np.asarray(preds, dtype="float32")
    return _metrics(y_true, y_pred, kind, horizon, fit_s, pred_s)


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    kind: ModelName,
    horizon: int,
    fit_s: float,
    pred_s: float,
) -> HorizonResult:
    eps = 1e-3
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(np.abs(y_true)), eps))
    smape = float(
        np.mean(2 * np.abs(y_true - y_pred) / np.maximum(np.abs(y_true) + np.abs(y_pred), eps))
    )
    # Approximate 80% PI as +/- 1.28 sigma of (y_true - y_pred); coverage = fraction inside.
    residuals = y_true - y_pred
    sigma = float(np.std(residuals))
    inside = (residuals >= -1.28 * sigma) & (residuals <= 1.28 * sigma)
    coverage = float(np.mean(inside))
    return HorizonResult(
        model=kind,
        horizon_days=horizon,
        n_predictions=int(y_true.size),
        mape=mape,
        wape=wape,
        smape=smape,
        coverage_80=coverage,
        fit_seconds=fit_s,
        predict_seconds=pred_s,
    )
