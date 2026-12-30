# NV Maser Digital Twin — developer task runner
# Usage: make <target>
# Requires: make (from Git for Windows or WSL), Python venv activated
#
# Every recipe is a plain command that also works without make. The lint,
# typecheck and test-cov recipes are the exact commands the CI workflow runs
# (tests/test_repo_hygiene.py compares them), so "passes here" and "passes in
# CI" mean the same thing. Their rules live in pyproject.toml, not in flags.

.PHONY: help install install-all test test-cov cov-html lint format typecheck check \
        config-defaults basis-check basis-sync validation-check validation-verify \
        imaging-exports imaging-exports-check \
        benchmark export sweep serve dataset train clean

help:   ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Install package with dev+api extras
	pip install -e ".[dev,api]"

install-all:  ## Install package with all optional extras
	pip install -e ".[dev,api,onnx,viz]"

test:  ## Run full test suite
	python -m pytest -q -n 4

test-cov:  ## Run the tests with the coverage gate from pyproject.toml (the CI command)
	python -m pytest -q -n 4 --cov --cov-report=term --cov-report=xml

cov-html:  ## Run the tests and write an HTML coverage report to htmlcov/
	python -m pytest -q -n 4 --cov --cov-report=html --cov-report=term-missing

lint:  ## Run ruff with the rules in pyproject.toml (the CI command)
	python -m ruff check src/ tests/ scripts/ benchmarks/ studies/validation/

format:  ## Auto-fix ruff lint issues
	python -m ruff check --fix src/ tests/ scripts/ benchmarks/ studies/validation/

typecheck:  ## Run mypy on the modules listed in pyproject.toml (the CI command)
	python -m mypy

check: lint typecheck test-cov  ## Everything CI checks

config-defaults:  ## Regenerate config/default.yaml from the defaults in the code
	python -m nv_maser config --defaults --output config/default.yaml

basis-check:  ## Check the design basis: consistent with itself, both copies agree
	python -m nv_maser.basis check

basis-sync:  ## Renew the package copy of the design basis after it was re-issued
	python -m nv_maser.basis sync

validation-check:  ## Exit 1 unless every validation record is current and sound
	python -m nv_maser.results check

validation-verify:  ## Every validation item and requirement: proven, open, and who owns it
	python -m nv_maser.results verify

imaging-exports:  ## Write the exports of the imaging head for the hardware repository (about 2 min)
	python -m nv_maser.imaging.export --write

imaging-exports-check:  ## Exit 1 unless those exports are what the model gives for the basis in force
	python -m nv_maser.imaging.export --check

benchmark:  ## Run inference benchmark
	python benchmarks/benchmark_inference.py

export:  ## Export model to ONNX (requires trained checkpoint)
	python scripts/export_onnx.py

sweep:  ## Run hyperparameter sweep (5 epochs, fast)
	python scripts/run_sweep.py --epochs 5

serve:  ## Start the FastAPI server on localhost:8000
	python -m nv_maser serve

dataset:  ## Build and cache the training dataset
	python -m nv_maser dataset

train:  ## Train the shimming controller
	python -m nv_maser train

clean:  ## Remove generated artifacts
	rm -rf dataset_cache/ training_curves.png .pytest_cache/ htmlcov/ .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
