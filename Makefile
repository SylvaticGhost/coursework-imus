# Targets wrap the CLI (`python -m src ...`). Override the interpreter with
#   make PY=.venv/python.exe test
PY ?= python

.PHONY: install run test welch tune-hw experiment doe figures clean

install:
	$(PY) -m pip install -e ".[dev]"

run:          ## replications of both policies (CRN), prints beta and mean inventory with 95 % CI
	$(PY) -m src run

test:         ## unit, deterministic, invariant and limit tests (report chapter 5)
	$(PY) -m pytest

welch:        ## pilot runs + Welch moving average -> warm-up length (report section 4.5)
	$(PY) -m src welch

tune-hw:      ## Holt-Winters smoothing parameters a, b, g on pilot replications
	$(PY) -m src tune-hw

experiment:   ## calibrate k and f to beta* = 0.95, then the 2^3 factorial design of chapter 6
	$(PY) -m src calibrate
	$(PY) -m src doe

doe:          ## 2^3 design with re-calibration in every point, regression and ANOVA (report chapter 6)
	$(PY) -m src doe

figures:      ## PNG/SVG figures for the report -> figures/
	$(PY) -m src.plots

clean:
	$(PY) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
