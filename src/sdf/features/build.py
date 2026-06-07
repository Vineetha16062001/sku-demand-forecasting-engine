"""Feature engineering for the panel: lag, rolling, calendar features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_lag_features(df: pd.DataFrame, lags: tuple[int, ...] = (1, 7, 14, 28)) -> pd.DataFrame:
    df = df.sort_values(["sku_id", "ds"]).reset_index(drop=True)
    for lag in lags:
        df[f"y_lag_{lag}"] = df.groupby("sku_id")["y"].shift(lag).astype("float32")
    return df


def add_rolling_features(df: pd.DataFrame, windows: tuple[int, ...] = (7, 28)) -> pd.DataFrame:
    df = df.sort_values(["sku_id", "ds"]).reset_index(drop=True)
    for w in windows:
        rolled = df.groupby("sku_id")["y"].shift(1).rolling(window=w, min_periods=1).mean()
        df[f"y_roll_mean_{w}"] = rolled.astype("float32")
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_weekend"] = df["dow"].isin([5, 6]).astype("int8")
    df["month"] = pd.to_datetime(df["ds"]).dt.month.astype("int8")
    df["week_of_month"] = (pd.to_datetime(df["ds"]).dt.day.astype("int8") - 1) // 7 + 1
    return df


def feature_columns() -> list[str]:
    return [
        "y_lag_1",
        "y_lag_7",
        "y_lag_14",
        "y_lag_28",
        "y_roll_mean_7",
        "y_roll_mean_28",
        "dow",
        "doy",
        "month",
        "is_weekend",
        "week_of_month",
        "is_promo",
        "store_id",
    ]


def fill_lag_nans(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=[np.float32, np.float64]).columns:
        df[col] = df[col].fillna(0.0)
    return df
