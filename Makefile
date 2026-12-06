SRC := mylib api cli gui scripts

.PHONY: install format format-check lint test run-api run-gui refactor all

install:
	uv sync --locked

format:
	uv run black $(SRC) tests

format-check:
	uv run black --check $(SRC) tests

lint:
	uv run pylint --rcfile=.pylintrc --recursive=y $(SRC)

test:
	uv run python -m pytest tests -vv --cov=mylib --cov=cli --cov=api --cov-fail-under=90

run-api:
	uv run uvicorn api.api:app --reload

run-gui:
	uv run python gui/app.py

refactor: format lint

all: install format-check lint test
