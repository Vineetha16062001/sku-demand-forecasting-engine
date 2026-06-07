"""Data generator tests."""

from __future__ import annotations

import pytest

from sdf.data.generate import generate_panel
from sdf.types import DatasetSpec


@pytest.mark.parametrize("seed", [11, 17, 23])
def test_deterministic(seed: int) -> None:
    a = generate_panel(DatasetSpec(n_skus=50, n_days=30, seed=seed))
    b = generate_panel(DatasetSpec(n_skus=50, n_days=30, seed=seed))
    import pandas as pd

    pd.testing.assert_frame_equal(a, b)


def test_panel_size_matches_spec() -> None:
    df = generate_panel(DatasetSpec(n_skus=100, n_days=60))
    assert len(df) == 100 * 60


def test_columns_present() -> None:
    df = generate_panel(DatasetSpec(n_skus=20, n_days=10))
    expected = {"sku_id", "store_id", "ds", "dow", "doy", "is_promo", "is_stockout", "y"}
    assert expected.issubset(set(df.columns))


def test_no_negative_demand() -> None:
    df = generate_panel(DatasetSpec(n_skus=50, n_days=30))
    assert (df["y"] >= 0).all()


def test_promo_rate_roughly_matches() -> None:
    df = generate_panel(DatasetSpec(n_skus=300, n_days=60, promo_rate=0.10))
    actual = df["is_promo"].mean()
    assert abs(actual - 0.10) < 0.03
