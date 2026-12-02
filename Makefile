PY ?= .venv/bin/python
GITHUB_REPO ?= KAruzhan/plant_disease_project

.PHONY: help setup data prepare train evaluate results control all test lint format artifacts checkpoints

help:
	@echo "setup      create .venv and install pinned dependencies"
	@echo "data       download PlantVillage, PlantDoc and DTD"
	@echo "prepare    build splits, leaf masks and PlantDoc folds"
	@echo "train      train every model (GPU, resumable)"
	@echo "evaluate   evaluate trained models and build all tables and figures"
	@echo "results    rebuild the cross-domain grid, tables and figures only"
	@echo "control    run the ResNet50 pretraining control"
	@echo "all        run data, prepare, train and evaluate"
	@echo "test       run the unit tests"
	@echo "lint       check code style"
	@echo "format     format the code"
	@echo "artifacts  export the final checkpoints to artifacts/checkpoints"
	@echo "checkpoints download the v1.0 release checkpoints and verify their hashes"

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements-dev.txt

data:
	$(PY) scripts/download_data.py

prepare:
	$(PY) -m src.make_splits
	$(PY) -m src.prepare_masks
	$(PY) -m src.prepare_plantdoc --plantdoc external/PlantDoc

train:
	scripts/run_all_sweeps.sh
	TRAIN_ONLY=1 PHASES="1 2 4 5" scripts/run_v2.sh

evaluate:
	scripts/finalize.sh
	$(PY) -m src.bias_probe
	PHASES="3 4 5 6" scripts/run_v2.sh

results:
	PHASES=6 scripts/run_v2.sh

control:
	scripts/run_resnet50_control.sh

all: data prepare train evaluate

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src scripts tests
	$(PY) -m ruff format --check src scripts tests

format:
	$(PY) -m ruff check --fix src scripts tests
	$(PY) -m ruff format src scripts tests

artifacts:
	$(PY) -m src.export_artifacts

checkpoints:
	@if command -v gh >/dev/null; then \
		gh release download v1.0 --repo $(GITHUB_REPO) --pattern '*.pt' --dir artifacts/checkpoints --skip-existing; \
	else \
		for f in $$($(PY) -c "import json; print(' '.join(e['file'] for e in json.load(open('artifacts/checkpoints/MANIFEST.json'))))"); do \
			[ -f artifacts/checkpoints/$$f ] || curl -fL -o artifacts/checkpoints/$$f https://github.com/$(GITHUB_REPO)/releases/download/v1.0/$$f; \
		done; \
	fi
	cd artifacts/checkpoints && $(abspath $(PY)) -c "import json; [print(e['sha256'] + '  ' + e['file']) for e in json.load(open('MANIFEST.json'))]" | sha256sum -c
