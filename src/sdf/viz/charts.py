"""Six chart families."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sdf.types import HorizonResult


def _save(fig: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def wape_by_horizon(rows: list[HorizonResult], out: Path) -> Path:
    horizons = sorted({r.horizon_days for r in rows})
    models = sorted({r.model.value for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = plt.get_cmap("tab10")
    for i, m in enumerate(models):
        ys = [
            next((r.wape for r in rows if r.model.value == m and r.horizon_days == h), 0.0)
            for h in horizons
        ]
        ax.plot(horizons, ys, marker="o", linewidth=2, label=m, color=palette(i))
    ax.set_xlabel("forecast horizon (days)")
    ax.set_ylabel("WAPE (lower = better)")
    ax.set_title("Weighted MAPE vs horizon")
    ax.set_xticks(horizons)
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, out)


def mape_bar(rows: list[HorizonResult], out: Path) -> Path:
    models = sorted({r.model.value for r in rows})
    horizons = sorted({r.horizon_days for r in rows})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(models))
    w = 0.8 / max(1, len(horizons))
    palette = plt.get_cmap("Dark2")
    for i, h in enumerate(horizons):
        ys = [
            next((r.mape for r in rows if r.model.value == m and r.horizon_days == h), 0.0)
            for m in models
        ]
        ax.bar(x + i * w - w * (len(horizons) - 1) / 2, ys, w, label=f"H={h}", color=palette(i))
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("MAPE")
    ax.set_title("Mean APE by model and horizon")
    ax.legend()
    return _save(fig, out)


def coverage_panel(rows: list[HorizonResult], out: Path) -> Path:
    models = sorted({r.model.value for r in rows})
    horizons = sorted({r.horizon_days for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = plt.get_cmap("Set2")
    for i, m in enumerate(models):
        ys = [
            next((r.coverage_80 for r in rows if r.model.value == m and r.horizon_days == h), 0.0)
            for h in horizons
        ]
        ax.plot(horizons, ys, marker="s", linewidth=2, label=m, color=palette(i))
    ax.axhline(0.80, color="black", linestyle="--", linewidth=0.8, label="target 0.80")
    ax.set_xlabel("horizon")
    ax.set_ylabel("empirical 80% PI coverage")
    ax.set_title("Prediction-interval coverage")
    ax.legend(loc="lower right")
    ax.set_xticks(horizons)
    ax.grid(alpha=0.3)
    return _save(fig, out)


def fit_time_bar(rows: list[HorizonResult], out: Path) -> Path:
    by_model: dict[str, float] = {}
    for r in rows:
        by_model[r.model.value] = by_model.get(r.model.value, 0.0) + r.fit_seconds
    models = sorted(by_model.keys())
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(models, [by_model[m] for m in models], color="#16C79A")
    ax.set_ylabel("total fit time (s)")
    ax.set_title("Fit time across horizons")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, out)


def best_model_by_horizon(rows: list[HorizonResult], out: Path) -> Path:
    horizons = sorted({r.horizon_days for r in rows})
    best = []
    for h in horizons:
        per_h = [r for r in rows if r.horizon_days == h]
        b = min(per_h, key=lambda r: r.wape)
        best.append((h, b.model.value, b.wape))
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar([f"H={h}" for h, _, _ in best], [w for _, _, w in best], color="#FFB400")
    for bar, (_h, m, w) in zip(bars, best, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, w, m, ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("best WAPE")
    ax.set_title("Best model per horizon (label = winning model)")
    return _save(fig, out)


def smape_heatmap(rows: list[HorizonResult], out: Path) -> Path:
    models = sorted({r.model.value for r in rows})
    horizons = sorted({r.horizon_days for r in rows})
    mat = np.full((len(models), len(horizons)), np.nan)
    for i, m in enumerate(models):
        for j, h in enumerate(horizons):
            v = next((r.smape for r in rows if r.model.value == m and r.horizon_days == h), None)
            if v is not None:
                mat[i, j] = v
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(horizons)))
    ax.set_xticklabels([f"H={h}" for h in horizons])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(
                    j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=9, color="black"
                )
    ax.set_title("sMAPE by (model, horizon)")
    fig.colorbar(im, ax=ax)
    return _save(fig, out)
