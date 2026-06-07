"""Runner smoke."""

from __future__ import annotations

from pathlib import Path

from sdf.runner import run


def test_runner_smoke_skip_xgb(tmp_path: Path) -> None:
    s = run(tmp_path / "out", n_skus=60, n_days=90, seed=1, skip_xgb=True)
    assert s["n_rows"] == 60 * 90
    # 3 baselines x 4 horizons = 12
    assert len(s["results"]) == 12
    assert (tmp_path / "out" / "summary.json").exists()
