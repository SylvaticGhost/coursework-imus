"""Independent replications of one policy: results, confidence intervals, optional multiprocessing.

Replication r draws its inputs from the streams of (base_seed, rep_offset + r), so the numbers do not
depend on the number of workers, and two policies run on the same replication numbers see identical
demand and lead times (common random numbers).
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats

from ..config import Config
from ..inputs.paths import build_inputs
from ..rng import Streams
from ..run import run_replication, simulate
from ..stats.metrics import Result
from ..stats.recorder import Recorder
from .policies import make_policy

CONFIDENCE = 0.95


@dataclass(frozen=True)
class Summary:
    """Mean of a criterion over n replications with the two-sided t confidence interval."""

    mean: float
    sd: float
    half_width: float        # NaN for n = 1
    n: int

    @property
    def interval(self) -> tuple[float, float]:
        return self.mean - self.half_width, self.mean + self.half_width


def summarize(values, level: float = CONFIDENCE) -> Summary:
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("summarize: no values")
    if n == 1:
        return Summary(float(x[0]), math.nan, math.nan, 1)
    sd = float(x.std(ddof=1))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * sd / math.sqrt(n))
    return Summary(float(x.mean()), sd, half, n)


@dataclass(frozen=True)
class Sample:
    """Results of the replications of one policy."""

    policy: str
    rep_offset: int
    results: tuple[Result, ...]

    def summary(self, metric: str | Callable[[Result], float], level: float = CONFIDENCE) -> Summary:
        """`metric` is a `Result` field name (e.g. "beta", "I_mean") or a function of a `Result`."""
        get = metric if callable(metric) else (lambda r: getattr(r, metric))
        return summarize((get(r) for r in self.results), level)


def _job(args) -> Result:
    cfg, policy, rep = args
    return run_replication(cfg, make_policy(cfg, policy), rep=rep)


def _series_job(args) -> np.ndarray:
    cfg, policy, rep = args
    rec = Recorder(cfg.horizon.T, cfg.N)
    simulate(cfg, make_policy(cfg, policy), rep=rep, recorder=rec)
    return rec.on_hand_network


def _map(fn, jobs: list, workers: int) -> list:
    if workers < 1:
        raise ValueError("workers: at least one")
    if workers == 1 or len(jobs) == 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(fn, jobs))


def run_replications(cfg: Config, policy: str, n: int, rep_offset: int = 0, workers: int = 1) -> Sample:
    """Replications `rep_offset … rep_offset + n − 1` of `policy` (θ must be set in `cfg`)."""
    if n < 1 or rep_offset < 0:
        raise ValueError("requires n >= 1 and rep_offset >= 0")
    make_policy(cfg, policy)                                    # fail early, in the parent process
    results = _map(_job, [(cfg, policy, rep_offset + r) for r in range(n)], workers)
    return Sample(policy, rep_offset, tuple(results))


def daily_network_on_hand(cfg: Config, policy: str, n: int, rep_offset: int = 0,
                          workers: int = 1) -> np.ndarray:
    """Daily on-hand stock of the whole network, shape (n, T): the output series of the Welch procedure."""
    if n < 1 or rep_offset < 0:
        raise ValueError("requires n >= 1 and rep_offset >= 0")
    make_policy(cfg, policy)
    return np.vstack(_map(_series_job, [(cfg, policy, rep_offset + r) for r in range(n)], workers))


def paths_of(cfg: Config, rep: int):
    """Input trajectories of replication `rep` (the same for every policy)."""
    return build_inputs(cfg, Streams(cfg.random.base_seed, rep))
