"""End-to-end runner."""

from __future__ import annotations

import json
from pathlib import Path

from sdf.bench.sweep import run_sweep
from sdf.data.generate import generate_panel
from sdf.types import DatasetSpec, HorizonResult
from sdf.viz.charts import (
    best_model_by_horizon,
    coverage_panel,
    fit_time_bar,
    mape_bar,
    smape_heatmap,
    wape_by_horizon,
)


def run(
    out_dir: Path, n_skus: int = 2330, n_days: int = 365, seed: int = 17, skip_xgb: bool = False
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = Path("results/figures")
    spec = DatasetSpec(n_skus=n_skus, n_days=n_days, seed=seed)
    df = generate_panel(spec)
    rows: list[HorizonResult] = run_sweep(df, skip_xgb=skip_xgb)

    wape_by_horizon(rows, figs / "wape_by_horizon.png")
    mape_bar(rows, figs / "mape_bar.png")
    coverage_panel(rows, figs / "coverage_panel.png")
    fit_time_bar(rows, figs / "fit_time.png")
    best_model_by_horizon(rows, figs / "best_per_horizon.png")
    smape_heatmap(rows, figs / "smape_heatmap.png")

    summary: dict[str, object] = {
        "n_rows": len(df),
        "n_skus": n_skus,
        "n_days": n_days,
        "results": [r.model_dump() for r in rows],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
