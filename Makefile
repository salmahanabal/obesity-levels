.PHONY: install lint test clean-data

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	pytest

clean-data:
	rm -rf data/processed
