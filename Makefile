export UV_CACHE_DIR=/home/$(USER)/goinfre/uv_cache
export HF_HOME=/home/$(USER)/goinfre/hf_home

PYTHON = python3 -m uv run python3
ARGS = index

install:
	pip install uv
	python3 -m uv sync

run:
	$(PYTHON) -m src $(ARGS)

debug:
	$(PYTHON) -m pdb -m src $(ARGS)

clean:
	rm -rf __pycache__
	rm -rf src/__pycache__
	rm -rf .mypy_cache

lint:
	python3 -m uv run flake8 src
	python3 -m uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint