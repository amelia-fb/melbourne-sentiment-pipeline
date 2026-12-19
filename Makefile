PY ?= .venv/bin/python

.PHONY: setup data run test all

setup:
	python3 -m venv .venv && $(PY) -m pip install -r requirements.txt

data:
	./scripts/download_data.sh

run:
	$(PY) -m src.pipeline --workers 8

test:
	$(PY) -m pytest -q

all: setup data test run
