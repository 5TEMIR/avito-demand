SHELL := /bin/bash
PY := .venv/bin/python
UV := uv
SAMPLE_FRAC ?= 0.5
INPUT ?= data/raw/avito/train.csv.zip
OUTPUT ?= reports/predictions.csv

.PHONY: all setup data db sql test train predict clean distclean

all: setup data db sql test

setup: .venv/.installed

.venv/.installed: requirements.txt
	@test -d .venv || $(UV) venv --python 3.11 .venv
	$(UV) pip install --python $(PY) -r requirements.txt
	@touch .venv/.installed

data: setup
	$(PY) -m src.data --sample-frac $(SAMPLE_FRAC)

db: data
	$(PY) -m src.build_db

sql: db
	$(PY) -m src.sql_report

test: setup
	$(PY) -m pytest -q

train:
	@echo "Обучение — в notebooks/avito_catboost.ipynb на Kaggle/Colab."

predict: setup
	$(PY) -m src.predict --input $(INPUT) --output $(OUTPUT)

clean:
	rm -f data/processed/*.parquet data/processed/split_summary.json data/analytics.db
	rm -f models/*.cbm models/*.json
	rm -f reports/*.csv reports/*.json reports/*.md reports/*.zip
	rm -f reports/figures/*.png
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

distclean: clean
	rm -rf .venv
