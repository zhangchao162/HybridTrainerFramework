.PHONY: install lint format clean build test

install:
	pip install -r requirements.txt

lint:
	ruff check .

format:
	ruff format .

build:
	python -m build

clean:
	rm -rf dist/ build/ *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

test:
	python -m pytest tests/ -v
