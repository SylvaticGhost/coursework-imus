# Targets wrap the CLI (`python -m src ...`). Override the interpreter with
#   make PY=.venv/python.exe test
PY ?= python

.PHONY: install run test welch tune-hw experiment figures clean

install:
	$(PY) -m pip install -e ".[dev]"

run:          ## one replication of both policies, prints beta and mean inventory
	$(PY) -m src run

test:         ## unit, deterministic, invariant and limit tests (report chapter 6)
	$(PY) -m pytest

welch:        ## pilot runs + Welch moving average -> warm-up length (report section 5.6)
	$(PY) -m src welch

tune-hw:      ## Holt-Winters smoothing parameters a, b, g on the warm-up year
	$(PY) -m src tune-hw

experiment:   ## calibrate k and f to beta* = 0.95, then the 2^4 factorial design (chapter 7)
	$(PY) -m src calibrate
	$(PY) -m src doe

figures:      ## PNG/SVG figures for the report -> figures/
	$(PY) -m src.plots

clean:
	$(PY) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
