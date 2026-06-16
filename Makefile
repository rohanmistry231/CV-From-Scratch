.PHONY: install test lint lint-fix run-all notebooks clean

install:
	pip install -e .

test:
	pytest tests/ -v --tb=short

lint:
	ruff check .

lint-fix:
	ruff check --fix .

run-all:
	python scripts/run_all_examples.py

notebooks:
	jupyter notebook notebooks/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
