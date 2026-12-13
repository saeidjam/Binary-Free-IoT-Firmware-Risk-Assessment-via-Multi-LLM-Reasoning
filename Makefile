PY ?= python
OUT ?= outputs

.PHONY: install dev test lint reproduce numerical comparative cve check-llm perturbation proxy clean

install:
	$(PY) -m pip install -e .

dev:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

reproduce:
	firmrisk reproduce --out $(OUT)

numerical:
	firmrisk numerical --out $(OUT)

comparative:
	firmrisk comparative --out $(OUT)

cve:
	firmrisk cve --out $(OUT)

check-llm:
	firmrisk check-llm

perturbation:
	firmrisk perturbation --out $(OUT)

proxy:
	firmrisk proxy --out $(OUT)

clean:
	rm -rf $(OUT) .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
