"""Cross-model sweep at horizons {1, 7, 14, 28}."""

from __future__ import annotations

import pandas as pd

from sdf.models.baselines import ewma_4wk, naive_last7, seasonal_naive
from sdf.models.xgb_direct import fit_predict_xgb
from sdf.types import HorizonResult


def run_sweep(
    df: pd.DataFrame, horizons: tuple[int, ...] = (1, 7, 14, 28), skip_xgb: bool = False
) -> list[HorizonResult]:
    rows: list[HorizonResult] = []
    for h in horizons:
        rows.append(naive_last7(df, h))
        rows.append(seasonal_naive(df, h))
        rows.append(ewma_4wk(df, h))
        if not skip_xgb:
            rows.append(fit_predict_xgb(df, h))
    return rows
