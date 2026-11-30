"""Welch's procedure for the length of the warm-up period (report section 1.2, chapter 5).

Output series: the on-hand stock of the whole network at the end of day d (the integrand of Ī, (4.31)),
averaged over n pilot replications, then smoothed with a centred moving average (Welch 1983): the value
for day i uses days i−h … i+h, the window shrinks to i−min(i,h) … i+min(i,h) at the start, and values
for the last h days do not exist. The warm-up ends where the smoothed curve stays inside a band of
± `tol` around its long-run level (the mean of the second half of the smoothed curve). If the curve
still leaves the band inside that half the policy is `NOT_SETTLED` and no length is suggested. The result is a *suggestion*: `HorizonParams.T_w` is not changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..config import Config
from .policies import policy_spec, with_theta
from .replications import daily_network_on_hand

WEEK = 7


class Settling(Enum):
    SETTLED = "settled"
    NOT_SETTLED = "not_settled"


@dataclass(frozen=True)
class WelchResult:
    policy: str
    theta: float
    mean_series: np.ndarray        # Ȳ_d over the replications, length T
    smoothed: np.ndarray           # moving average, length T − h
    settling: Settling
    settle_day: int | None         # first day of the band (0-based), None if NOT_SETTLED
    level: float                   # long-run level of the smoothed curve


def moving_average(y, half_window: int) -> np.ndarray:
    """Welch's centred moving average with half-width h = `half_window`; length len(y) − h."""
    y = np.asarray(y, dtype=float)
    h = half_window
    if h < 1 or len(y) <= h:
        raise ValueError("moving_average: requires 1 <= half_window < len(y)")
    c = np.concatenate(([0.0], np.cumsum(y)))
    i = np.arange(len(y) - h)
    w = np.minimum(i, h)
    lo, hi = i - w, i + w + 1
    return (c[hi] - c[lo]) / (hi - lo)


def settling_day(smoothed, tol: float) -> tuple[Settling, int | None, float]:
    """(status, first day after which the curve stays within ±tol of its level, level).

    The long-run level is the mean of the second half of the smoothed curve; if the curve still leaves
    the band inside that half, the series has not reached a steady state (`NOT_SETTLED`).
    """
    s = np.asarray(smoothed, dtype=float)
    half = len(s) // 2
    level = float(s[half:].mean())
    outside = np.flatnonzero(np.abs(s - level) > tol * abs(level))
    day = 0 if len(outside) == 0 else int(outside[-1]) + 1
    if day > half:
        return Settling.NOT_SETTLED, None, level
    return Settling.SETTLED, day, level


def welch_policy(cfg: Config, policy: str, workers: int = 1) -> WelchResult:
    """Welch's procedure for one policy at its middle parameter value."""
    w = cfg.welch
    theta = w.k_mid if policy_spec(policy)[1] == "k" else w.f_mid
    cfg_theta = with_theta(cfg, policy, theta)
    series = daily_network_on_hand(cfg_theta, policy, w.n_rep, w.rep_offset, workers)
    mean = series.mean(axis=0)
    smoothed = moving_average(mean, w.half_window)
    status, day, level = settling_day(smoothed, w.tol)
    return WelchResult(policy, theta, mean, smoothed, status, day, level)


def welch(cfg: Config, workers: int = 1, policies: tuple[str, ...] = ("push", "pull")) -> list[WelchResult]:
    return [welch_policy(cfg, p, workers) for p in policies]


def recommended_warmup(results: list[WelchResult]) -> int | None:
    """Longest settling day of the policies, rounded up to whole weeks; None if one did not settle."""
    if any(r.settling is Settling.NOT_SETTLED for r in results):
        return None
    longest = max(r.settle_day for r in results)
    return -(-longest // WEEK) * WEEK
