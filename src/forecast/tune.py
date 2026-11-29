"""Choice of the Holt–Winters constants a, b, g (report section 4.4: "minimising the mean squared
forecast error"), the `tune-hw` command.

Objective: the mean over series and weeks of (y_t − ŷ_t)², where ŷ_t is the one-step forecast of
`HoltWinters.update` and y_t is the weekly demand of a region (week w = days 7w+1 … 7w+7, the same
alignment as the push policy). The series come from pilot replications (`TuneParams`), so the
experiment replications are not used. The demand paths are policy-independent, which avoids the
circularity of fitting on sales that depend on the forecast. One set of constants is used for every
node, regions and CW alike; the CW series (regional orders) is not fitted separately.

Search: a log-spaced grid over (a, b, g), then L-BFGS-B from the best grid point inside the bounds.
Deterministic. ASSUMPTIONS (the report gives only the criterion): the pilot replications and the
whole-horizon window replace the "transition year" (see `TuneParams`); the optimum may lie on a
bound (reported in `TuneResult.at_bound`).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..config import Config
from ..inputs.calendar import DAYS_IN_WEEK
from ..inputs.paths import build_inputs
from ..rng import Streams
from .holt_winters import ForecastError, HoltWinters, initial_season


@dataclass(frozen=True)
class TuneResult:
    a: float
    b: float
    g: float
    mse: float                      # mean squared one-step error at the optimum
    n_series: int                   # regional series used (n_rep · N)
    n_weeks: int                    # weeks per series
    n_evals: int                    # objective evaluations
    at_bound: tuple[str, ...]       # names of the constants that ended on a bound of the search range


def weekly_series(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Weekly regional demand of the pilot replications and the regional means μ_i of each series.

    Returns (y, mu): y has shape (n_rep · N, W), W = ⌊(T − 1) / 7⌋ weeks (week w = days 7w+1 … 7w+7).
    """
    t = cfg.tune
    weeks = (cfg.horizon.T - 1) // DAYS_IN_WEEK
    rows, mus = [], []
    for rep in range(t.rep_offset, t.rep_offset + t.n_rep):
        demand = build_inputs(cfg, Streams(cfg.random.base_seed, rep)).demand
        for i in range(cfg.N):
            days = demand[i, 1:1 + DAYS_IN_WEEK * weeks]
            rows.append(days.reshape(weeks, DAYS_IN_WEEK).sum(axis=1))
            mus.append(cfg.demand.mu[i])
    return np.array(rows, dtype=float), np.array(mus)


def mean_squared_error(cfg: Config, y: np.ndarray, mu: np.ndarray, a: float, b: float, g: float) -> float:
    """Mean of (y_t − ŷ_t)² of the one-step forecasts over all series and weeks; +∞ if the recursion breaks."""
    season = initial_season(cfg)
    total = 0.0
    try:
        for series, m in zip(y, mu):
            hw = HoltWinters(level=DAYS_IN_WEEK * m, season=season, a=a, b=b, g=g,
                             omega=cfg.push.omega, sigma_per_mad=cfg.push.sigma_per_mad)
            for v in series:
                total += (v - hw.update(v)) ** 2
    except ForecastError:
        return float("inf")
    return total / y.size


def tune_hw(cfg: Config) -> TuneResult:
    """Constants a, b, g minimising the mean squared one-step forecast error (see the module docstring)."""
    lo, hi = cfg.tune.bounds
    y, mu = weekly_series(cfg)
    n_evals = 0

    def objective(x) -> float:
        nonlocal n_evals
        n_evals += 1
        return mean_squared_error(cfg, y, mu, *map(float, x))

    grid = np.geomspace(lo, hi, cfg.tune.grid_points)
    best = min(itertools.product(grid, repeat=3), key=objective)
    res = minimize(objective, np.array(best), method="L-BFGS-B", bounds=[(lo, hi)] * 3)
    x = np.clip(res.x, lo, hi)
    if objective(x) > objective(best):                          # never worse than the grid optimum
        x = np.array(best)
    mse = objective(x)
    names = ("a", "b", "g")
    tol = 1e-9
    at_bound = tuple(n for n, v in zip(names, x) if abs(v - lo) < tol or abs(v - hi) < tol)
    return TuneResult(a=float(x[0]), b=float(x[1]), g=float(x[2]), mse=float(mse), n_series=len(y),
                      n_weeks=y.shape[1], n_evals=n_evals, at_bound=at_bound)
