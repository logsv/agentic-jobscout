.PHONY: setup lint test run clean install-dev help

# Default target
help:
	@echo "Available targets:"
	@echo "  setup      - Install project dependencies"
	@echo "  install-dev - Install with development dependencies"
	@echo "  lint       - Run code linting with ruff and mypy"
	@echo "  test       - Run pytest test suite"
	@echo "  run        - Run the main application"
	@echo "  clean      - Clean up build artifacts"

# Install project dependencies
setup:
	pip install -e .

# Install with development dependencies  
install-dev:
	pip install -e ".[dev]"

# Run linting
lint:
	ruff check .
	ruff format --check .
	mypy jobscout/

# Fix linting issues
format:
	ruff format .
	ruff check --fix .

# Run tests
test:
	pytest

# Run tests with coverage
test-cov:
	pytest --cov=jobscout --cov-report=html --cov-report=term

# Run the main application
run:
	python -m jobscout.run

# Run scheduled job search
schedule:
	python -m jobscout.schedule

# Clean build artifacts
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# Initialize database
init-db:
	python -c "from jobscout.db import create_engine, init_db; from dotenv import load_dotenv; import os; load_dotenv(); init_db(create_engine(os.getenv('DATABASE_URL', 'sqlite:///./jobs.db')))"

# Docker targets
docker-build:
	docker build -t jobscout .

docker-run:
	docker run --rm -it --env-file .env jobscout

# Development workflow
dev-setup: install-dev init-db
	@echo "Development environment ready!"

# CI pipeline
ci: lint test
	@echo "CI checks passed!"