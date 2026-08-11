# Convenience targets. On Windows without make, call the scripts directly --
# `python scripts/run_all.py` does everything these targets do.

PYTHON ?= python
VARIANT ?= synthetic
MODEL ?= lightgbm

.PHONY: help setup data embeddings features train serve parity loadtest drift test all clean

help:
	@echo "make setup       install dependencies into the active environment"
	@echo "make all         full pipeline (VARIANT=$(VARIANT) MODEL=$(MODEL))"
	@echo "make data        fetch MIND or generate synthetic data"
	@echo "make embeddings  encode the catalogue and build the FAISS index"
	@echo "make features    run the Spark point-in-time feature pipeline"
	@echo "make train       train, evaluate, calibrate, export ONNX"
	@echo "make serve       run the API on :8000"
	@echo "make parity      offline/online feature parity check (needs serve)"
	@echo "make loadtest    latency benchmark (needs serve)"
	@echo "make drift       PSI + calibration report"
	@echo "make test        run the test suite"

setup:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e .

data:
	$(PYTHON) scripts/prepare_data.py --variant $(VARIANT)

embeddings:
	$(PYTHON) scripts/build_embeddings.py --variant $(VARIANT)

features:
	$(PYTHON) scripts/build_features.py --variant $(VARIANT)

train:
	$(PYTHON) scripts/train.py --model $(MODEL)

serve:
	$(PYTHON) scripts/serve.py

parity:
	$(PYTHON) scripts/check_parity.py --rows 1000

loadtest:
	$(PYTHON) scripts/loadtest.py --requests 1500 --concurrency 1 --candidates 0

drift:
	$(PYTHON) scripts/check_drift.py

test:
	$(PYTHON) -m pytest tests -q

all:
	$(PYTHON) scripts/run_all.py --variant $(VARIANT) --model $(MODEL)

clean:
	rm -rf data/processed artifacts reports
