"""Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console

from sdf.runner import run

app = typer.Typer(no_args_is_help=True, help="SKU demand forecasting engine.")
console = Console()


@app.command()
def info() -> None:
    console.print("sku-demand-forecasting-engine: see `sdf bench --help`.")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_skus: int = typer.Option(2330),
    n_days: int = typer.Option(365),
    seed: int = typer.Option(17),
    skip_xgb: bool = typer.Option(False, help="skip XGBoost (CI/CPU-friendly)"),
) -> None:
    res = run(out_dir, n_skus=n_skus, n_days=n_days, seed=seed, skip_xgb=skip_xgb)
    rows = cast(list[dict[str, Any]], res["results"])
    n_models = len({str(r["model"]) for r in rows})
    console.print_json(json.dumps({"n_rows": res["n_rows"], "n_models": n_models}, default=str))


if __name__ == "__main__":
    app()
