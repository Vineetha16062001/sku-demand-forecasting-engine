"""XGBoost direct multi-horizon forecaster."""

from __future__ import annotations

import time

import pandas as pd
import xgboost as xgb

from sdf.features.build import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    feature_columns,
    fill_lag_nans,
)
from sdf.models.baselines import _metrics, _split_panel
from sdf.types import HorizonResult, ModelName


def fit_predict_xgb(df: pd.DataFrame, horizon: int, n_rounds: int = 80) -> HorizonResult:
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_calendar_features(df)
    df = fill_lag_nans(df)
    train, holdout = _split_panel(df, holdout_days=horizon)
    feats = feature_columns()
    X_train = train[feats].to_numpy(dtype="float32")
    y_train = train["y"].to_numpy(dtype="float32")
    X_test = holdout[feats].to_numpy(dtype="float32")
    y_test = holdout["y"].to_numpy(dtype="float32")
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    params = {
        "objective": "reg:squarederror",
        "eta": 0.1,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "verbosity": 0,
    }
    t0 = time.perf_counter()
    booster = xgb.train(params, dtrain, num_boost_round=n_rounds)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    y_pred = booster.predict(dtest)
    pred_s = time.perf_counter() - t1
    return _metrics(y_test, y_pred, ModelName.XGBOOST_DIRECT, horizon, fit_s, pred_s)
