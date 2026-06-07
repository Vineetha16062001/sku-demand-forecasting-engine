.PHONY: install lint fmt typecheck test bench bench-large pdf clean
install: ; uv sync --extra dev
lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
fmt:
	uv run ruff format src tests
	uv run ruff check --fix src tests
typecheck: ; uv run mypy src
test: ; uv run pytest -v
# default bench targets 2,330 SKUs x 365 days = 850,450 rows; trains XGBoost
bench: ; uv run sdf bench --out-dir runs/latest --n-skus 2330 --n-days 365
# baselines only (faster, useful for CI smoke)
bench-fast: ; uv run sdf bench --out-dir runs/fast --n-skus 300 --n-days 90 --skip-xgb
pdf:
	cd docs/_report && pandoc research_report.md -o ../research_report.pdf \
	    --pdf-engine=xelatex --toc --toc-depth=2 --number-sections \
	    -V geometry:margin=1in -V fontsize=11pt \
	    -V mainfont="Helvetica" -V monofont="Menlo" \
	    -V linkcolor=blue -V urlcolor=blue -V linestretch=1.15 \
	    || echo "pandoc + xelatex required"
clean: ; rm -rf runs/* .pytest_cache .mypy_cache .ruff_cache
