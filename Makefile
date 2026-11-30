.PHONY: install lint test data clean-data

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
