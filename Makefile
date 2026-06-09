.PHONY: install test run-demo clean

install:
	uv sync

test:
	PYTHONPATH=src uv run pytest tests/

run-demo:
	@echo "Usage: make run-demo script=examples/naive_rag.py"
	@if [ -n "$(script)" ]; then PYTHONPATH=src PYTHONWARNINGS="ignore" uv run $(script); else echo "Please specify a script."; fi

clean:
	rm -rf __pycache__ .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf data/*
