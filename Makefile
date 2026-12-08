.PHONY: install dev run test lint fmt experiment docker clean

install:
	pip install -r requirements.txt

dev: install
	pip install pytest httpx ruff mypy

run:
	uvicorn app.main:app --reload --port 8000

test:
	pytest

lint:
	ruff check app tests
	mypy app

fmt:
	ruff check --fix app tests

experiment:
	python -c "import json; from app.ml.baseline import run_experiment as r; x=r(); print(json.dumps({k: x[k] for k in ('trained_on','before','after','per_type')}, ensure_ascii=False, indent=2))"

docker:
	docker compose up --build

clean:
	rm -rf data .pytest_cache .ruff_cache .mypy_cache
