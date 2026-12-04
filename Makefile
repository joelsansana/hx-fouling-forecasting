.PHONY: install lint format typecheck test test-fast check pre-commit guard-ids synthetic demo regression clean help

PYTHON_VERSION ?= 3.13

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

test: ## pytest with coverage gate (>= 80 %)
	uv run pytest

test-fast: ## pytest without coverage
	uv run pytest --no-cov -q

pre-commit: ## run every pre-commit hook on all files
	uv run pre-commit run --all-files

guard-ids: ## no real product ids as dict keys / collection members, no campaign-id list (XO greps; raw grep hits are explained in the Phase 1 report)
	@! git grep -nE '[{[,][[:space:]]*(12|37|40|42|43|56)[[:space:]]*[][,}]' -- src configs docs README.md data/README.md tests
	@! git grep -nE '\b(12|37|40|42|43|56)[[:space:]]*:' -- src configs docs README.md data/README.md
	@! git grep -nE '[[,][[:space:]]*(29|3[0-7])[[:space:]]*[][,]' -- src configs docs README.md data/README.md
	@echo "guard-ids: clean"

synthetic: ## regenerate the tracked synthetic fixtures
	uv run hxfouling synthetic --hx A --out data/synthetic/hx_a_raw.csv
	uv run hxfouling synthetic --hx B --out data/synthetic/hx_b_raw.csv

demo: ## end-to-end synthetic demo (forecast + MC cone)
	uv run hxfouling demo --hx A

regression: ## golden regression against the original artefacts (needs data/raw)
	uv run hxfouling regression --hx A
	uv run hxfouling regression --hx B

check: lint typecheck test guard-ids ## everything CI runs

clean: ## remove caches and reports
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov reports/hx_a reports/hx_b reports/demo_forecast.png

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?##"}; {printf "  %-14s %s\n", $$1, $$2}'
