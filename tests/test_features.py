"""Feature engineering tests."""

from __future__ import annotations

import pandas as pd

from sdf.data.generate import generate_panel
from sdf.features.build import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    feature_columns,
    fill_lag_nans,
)
from sdf.types import DatasetSpec


def _small() -> pd.DataFrame:
    return generate_panel(DatasetSpec(n_skus=10, n_days=60))


def test_lag_features_lengths() -> None:
    df = add_lag_features(_small())
    for lag in (1, 7, 14, 28):
        assert f"y_lag_{lag}" in df.columns


def test_rolling_features_present() -> None:
    df = add_rolling_features(_small())
    assert "y_roll_mean_7" in df.columns
    assert "y_roll_mean_28" in df.columns


def test_calendar_adds_columns() -> None:
    df = add_calendar_features(_small())
    assert {"is_weekend", "month", "week_of_month"}.issubset(df.columns)


def test_feature_columns_consistent() -> None:
    cols = feature_columns()
    assert "y_lag_1" in cols
    assert "y_lag_28" in cols
    assert len(cols) == len(set(cols))


def test_fill_lag_nans_clears_floats() -> None:
    df = add_lag_features(_small())
    df = fill_lag_nans(df)
    for c in df.select_dtypes(include="float").columns:
        assert df[c].isna().sum() == 0
