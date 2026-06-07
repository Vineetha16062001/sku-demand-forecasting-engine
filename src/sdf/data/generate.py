"""Synthetic SKU-day-store demand panel calibrated to retail M5-style data.

Each SKU has a base level, a weekly seasonality coefficient, an annual
seasonality coefficient, and per-store multipliers. Promotions (Bernoulli)
double demand on the promo day. Stock-out days zero out demand. The result
matches the shape of the public M5 / Favorita-style competition panels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sdf.types import DatasetSpec


def generate_panel(spec: DatasetSpec) -> pd.DataFrame:
    rng = np.random.default_rng(spec.seed)
    sku_ids = np.arange(spec.n_skus)
    base_levels = rng.lognormal(mean=2.5, sigma=0.7, size=spec.n_skus).astype("float32")
    weekly_amp = rng.uniform(0.05, 0.35, size=spec.n_skus).astype("float32")
    annual_amp = rng.uniform(0.05, 0.45, size=spec.n_skus).astype("float32")
    store_mults = rng.uniform(0.55, 1.45, size=spec.n_stores).astype("float32")
    promo_mask = rng.random(size=(spec.n_skus, spec.n_days)) < spec.promo_rate
    stockout_mask = rng.random(size=(spec.n_skus, spec.n_days)) < 0.005

    days = pd.date_range("2024-01-01", periods=spec.n_days, freq="D")
    dow = np.array([d.weekday() for d in days])
    doy = np.array([d.dayofyear for d in days])

    # Build the SKU x day matrix once, then attribute to stores.
    weekly_signal = np.cos(2 * np.pi * dow / 7.0)
    annual_signal = np.sin(2 * np.pi * doy / 365.0)
    panel = (
        base_levels[:, None]
        * (1 + weekly_amp[:, None] * weekly_signal[None, :])
        * (1 + annual_amp[:, None] * annual_signal[None, :])
    ).astype("float32")
    panel *= np.where(promo_mask, 2.0, 1.0).astype("float32")
    panel *= np.where(stockout_mask, 0.0, 1.0).astype("float32")
    panel += rng.normal(0, 0.5, size=panel.shape).astype("float32")
    panel = np.clip(panel, 0, None).round().astype("int32")

    # Materialize SKU x day rows, then aggregate to store level for the final
    # output. We pick one store per (SKU, day) to keep the panel size at
    # n_skus * n_days (~850k rows) while still adding store-level variation.
    chosen_store = rng.integers(0, spec.n_stores, size=(spec.n_skus, spec.n_days))
    multipliers = store_mults[chosen_store]
    panel_with_store = (panel.astype("float32") * multipliers).round().astype("int32")

    sku_grid, day_grid = np.meshgrid(sku_ids, np.arange(spec.n_days), indexing="ij")
    df = pd.DataFrame(
        {
            "sku_id": sku_grid.ravel().astype("int32"),
            "store_id": chosen_store.ravel().astype("int32"),
            "ds": np.array(days)[day_grid.ravel()],
            "dow": dow[day_grid.ravel()].astype("int8"),
            "doy": doy[day_grid.ravel()].astype("int16"),
            "is_promo": promo_mask.ravel().astype("bool"),
            "is_stockout": stockout_mask.ravel().astype("bool"),
            "y": panel_with_store.ravel(),
        }
    )
    return df
