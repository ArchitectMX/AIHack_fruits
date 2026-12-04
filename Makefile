.DEFAULT_GOAL := run

# Override with make run PYTHON=/path/to/python3.12 when needed.
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif command -v python3.12 >/dev/null; then echo python3.12; else echo python3; fi)

.PHONY: run setup test
run setup test:
	"$(PYTHON)" scripts/launch.py $@
