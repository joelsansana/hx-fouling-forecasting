.PHONY: install lint format typecheck test test-fast check pre-commit guard-ids synthetic demo regression \
	experiment-a experiment-ab hybrid notebooks docs-figure clean help

PYTHON_VERSION ?= 3.13
VARIANT ?= serial

install: ## create the venv from the lock file
	uv sync

lint: ## ruff lint (no changes)
	uv run ruff check .
	uv run ruff format --check .

format: ## ruff auto-fix + format
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## mypy strict on src/
	uv run mypy

test: ## pytest with the whole-suite coverage gate (>= 80 %)
	uv run pytest --cov-fail-under=80

test-fast: ## pytest without coverage
	uv run pytest --no-cov -q

pre-commit: ## run every pre-commit hook on all files
	uv run pre-commit run --all-files

GUARD_PATHS := src experiments configs docs tools notebooks README.md data/README.md tests
guard-ids: ## no real product ids as dict keys / collection members, no campaign-id list (XO greps; raw grep hits are explained in the Phase reports)
	@! git grep -nE '[{[,][[:space:]]*(12|37|40|42|43|56)[[:space:]]*[][,}]' -- $(GUARD_PATHS)
	@! git grep -nE '\b(12|37|40|42|43|56)[[:space:]]*:' -- $(GUARD_PATHS)
	@! git grep -nE '[[,][[:space:]]*(29|3[0-7])[[:space:]]*[][,]' -- $(GUARD_PATHS)
	@echo "guard-ids: clean"

synthetic: ## regenerate the tracked synthetic fixtures
	uv run hxfouling synthetic --hx A --out data/synthetic/hx_a_raw.csv
	uv run hxfouling synthetic --hx B --out data/synthetic/hx_b_raw.csv

demo: ## end-to-end synthetic demo (forecast + MC cone)
	uv run hxfouling demo --hx A

regression: ## golden regression against the original artefacts (needs data/raw)
	uv run hxfouling regression --hx A
	uv run hxfouling regression --hx B

experiment-a: ## the forecasting experiment of one train (real data via configs/hx_a.yaml; add SYNTHETIC=--synthetic)
	uv run python experiments/forecast_a.py $(SYNTHETIC)

experiment-ab: ## the A -> B transfer experiment (private configs/private/transfer_a_to_b.yaml; add SYNTHETIC=--synthetic)
	uv run python experiments/transfer_a_to_b.py $(SYNTHETIC)

hybrid: ## one hybrid strategy over repeated splits (VARIANT=competitive|cooperative_high|cooperative_high2|cooperative_low|serial)
	uv run python experiments/hybrid.py --variant $(VARIANT) $(SYNTHETIC)

notebooks: ## execute the three notebooks top-to-bottom on synthetic data, then strip their outputs
	uv run jupyter nbconvert --execute --to notebook --inplace notebooks/01_forecasting_walkthrough.ipynb
	uv run jupyter nbconvert --execute --to notebook --inplace notebooks/02_transfer_a_to_b.ipynb
	uv run jupyter nbconvert --execute --to notebook --inplace notebooks/03_hybrid_variants.ipynb
	uv run nbstripout notebooks/*.ipynb

docs-figure: ## regenerate the README figure from synthetic data
	uv run python tools/readme_figure.py

check: lint typecheck test guard-ids ## everything CI runs

clean: ## remove caches and reports
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov reports/hx_a reports/hx_b reports/demo_forecast.png

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?##"}; {printf "  %-14s %s\n", $$1, $$2}'
