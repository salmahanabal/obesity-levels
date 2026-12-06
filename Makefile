.PHONY: install lint test data train evaluate app clean-data

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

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
