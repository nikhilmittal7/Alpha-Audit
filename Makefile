# Convenience Makefile (Windows users can run `.venv\Scripts\python.exe run_all.py` directly)
PYTHON ?= .venv/Scripts/python.exe

.PHONY: setup test run notebooks pdf all

setup:
	python -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) run_all.py

notebooks:
	$(PYTHON) src/build_notebooks.py
	$(PYTHON) -m nbconvert --to notebook --execute --inplace notebooks/01_data_cleaning.ipynb
	$(PYTHON) -m nbconvert --to notebook --execute --inplace notebooks/02_strategy_backtest.ipynb
	$(PYTHON) -m nbconvert --to notebook --execute --inplace notebooks/03_robustness_and_failure_analysis.ipynb

pdf:
	$(PYTHON) src/export_pdf.py

all: test run notebooks pdf
