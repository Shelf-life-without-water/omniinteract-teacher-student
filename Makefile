SHELL := /usr/bin/env bash
PYTHON ?= python

.PHONY: install test lint preflight manifest mock clean scan
install:
	$(PYTHON) -m pip install -e '.[media,eval,dev]'

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests tools

scan:
	$(PYTHON) tools/check_no_private_paths.py .

preflight:
	bash scripts/preflight.sh

manifest:
	bash scripts/build_stratified25_manifest.sh

mock:
	$(PYTHON) -m minicpmo_validation.cli run-suite --suite configs/suites/smoke_mock.yaml

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist outputs artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
