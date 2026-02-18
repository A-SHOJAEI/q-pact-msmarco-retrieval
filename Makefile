PYTHON ?= python
VENV ?= .venv
CONFIG ?= configs/smoke.yaml

# Cross-platform venv paths
ifeq ($(OS),Windows_NT)
  VENV_PY := $(VENV)/Scripts/python
  VENV_PIP := $(VENV)/Scripts/pip
else
  VENV_PY := $(VENV)/bin/python
  VENV_PIP := $(VENV)/bin/pip
endif

.PHONY: setup data train eval report all clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip setuptools wheel
	$(VENV_PIP) install -r requirements.txt

data: setup
	PYTHONPATH=src $(VENV_PY) -m qpact.cli data --config $(CONFIG)

train: setup
	PYTHONPATH=src $(VENV_PY) -m qpact.cli train --config $(CONFIG)

eval: setup
	PYTHONPATH=src $(VENV_PY) -m qpact.cli eval --config $(CONFIG)

report: setup
	PYTHONPATH=src $(VENV_PY) -m qpact.cli report --config $(CONFIG)

all: data train eval report

clean:
	rm -rf artifacts data/processed
