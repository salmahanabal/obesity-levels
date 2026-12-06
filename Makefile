.PHONY: install lint test data train evaluate app figures notebooks report clean-data

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest

clean-data:
	rm -rf data/processed

data:
	python -m obesity.data
	python -m obesity.preprocessing

train:
	python -m obesity.classification --reinitialiser
	python -m obesity.weight --reinitialiser

evaluate:
	python -m obesity.evaluation

app:
	streamlit run src/obesity/app.py

figures:
	python -m obesity.exploration
	python -m obesity.resultats_figures

notebooks:
	python scripts/construire_notebooks.py

report:
	python -m obesity.rapport
