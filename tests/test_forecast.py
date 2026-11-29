"""Holt–Winters forecast and MAD (report (4.17)–(4.21); TEST_PLAN "test_forecast").

The hand table uses a season of m = 2 weeks and all smoothing constants 1/2; the expected values were
worked out by hand (and cross-checked with an exact-fraction loop that shares no code with the module).
a, b, g are not tuned yet (`tune-hw` comes in step 4): the tests set them explicitly.
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT
from src.forecast.holt_winters import ForecastError, HoltWinters, initial_season
from src.inputs.calendar import DAYS_IN_WEEK
from src.inputs.paths import build_inputs
from src.rng import Streams

PUSH = replace(DEFAULT.push, a=0.2, b=0.05, g=0.1)
CFG = replace(DEFAULT, push=PUSH)


def _toy(**kw):
    args = dict(level=100.0, season=[1.2, 0.8], a=0.5, b=0.5, g=0.5, omega=0.5)
    return HoltWinters(**{**args, **kw})


# Hand table, y = (132, 72, 126): state after each week.
# (one-step forecast made before the week, ℓ, u, c_0, c_1, MAD)
HAND = [
    (120.0, 105.0, 2.5, 1.2285714285714286, 0.8, 6.0),
    (86.0, 98.75, -1.875, 1.2285714285714286, 0.7645569620253164, 10.0),
    (119.01785714285714, 99.71656976744185, -0.45421511627906974,
     1.2460764000957865, 0.7645569620253164, 8.491071428571429),
]


# 1 ------------------------------------------------------------------------------------------
def test_recursion_hand_table():
    hw = _toy()
    for y, (y_hat, level, trend, c0, c1, mad) in zip((132, 72, 126), HAND):
        assert hw.update(y) == pytest.approx(y_hat, rel=1e-12)
        assert hw.level == pytest.approx(level, rel=1e-12)
        assert hw.trend == pytest.approx(trend, rel=1e-12)
        assert hw._season == pytest.approx([c0, c1], rel=1e-12)
        assert hw.mad == pytest.approx(mad, rel=1e-12)
    assert hw.n == 3


# 2 ------------------------------------------------------------------------------------------
def test_pure_seasonal_series_has_no_error():
    season = [1.2, 0.8, 1.0]
    hw = _toy(season=season, level=700.0)
    for t in range(30):
        assert hw.update(700.0 * season[t % 3]) == pytest.approx(700.0 * season[t % 3], rel=1e-12)
    assert hw.level == pytest.approx(700.0) and hw.trend == pytest.approx(0.0, abs=1e-9)
    assert hw.mad == pytest.approx(0.0, abs=1e-9) and hw.sigma_w == pytest.approx(0.0, abs=1e-9)
    assert hw._season == pytest.approx(season)


# 3 ------------------------------------------------------------------------------------------
def test_multi_step_forecast():
    hw = _toy()
    # before any observation: ℓ_0 = 100, u_0 = 0, weeks 0 and 1 carry c = 1.2 and 0.8, then it repeats
    assert [hw.forecast(h) for h in (1, 2)] == [120.0, 80.0]
    hw.update(132)
    # after week 0: (ℓ + h·u)·c_(t+h−m); h = 1 is week 1 (c = 0.8), h = m = 2 is week 2 with the NEW c_0
    assert hw.forecast(1) == pytest.approx(86.0)
    assert hw.forecast(2) == pytest.approx(135.14285714285714)
    hw.update(72)
    assert hw.forecast(1) == pytest.approx(119.01785714285714)
    assert hw.forecast(2) == pytest.approx(72.63291139240506)
    for h in (0, 3):
        with pytest.raises(ValueError):
            hw.forecast(h)


# 4 ------------------------------------------------------------------------------------------
def test_mad_and_sigma():
    hw = _toy(omega=0.5, sigma_per_mad=1.25)
    hw.update(132)                                   # |132 − 120| = 12, MAD_0 = 0 → 6
    assert hw.mad == 6.0 and hw.sigma_w == 7.5       # σ_w = 1.25·MAD
    hw = _toy(mad=4.0)                               # a given MAD_0 is smoothed, not replaced
    hw.update(132)
    assert hw.mad == pytest.approx(0.5 * 12 + 0.5 * 4)


# 5 ------------------------------------------------------------------------------------------
def test_cumulative_demand():
    hw = _toy()
    hw.update(132)                                   # forecasts: 86 (week 1), 135.142857… (week 2)
    f1, f2 = hw.forecast(1), hw.forecast(2)
    assert hw.demand(0) == 0.0
    assert hw.demand(DAYS_IN_WEEK) == pytest.approx(f1)
    assert hw.demand(10.5) == pytest.approx(f1 + 0.5 * f2)         # one week + half of the next
    assert hw.demand(2 * DAYS_IN_WEEK) == pytest.approx(f1 + f2)   # the whole season
    for bad in (-1, 2 * DAYS_IN_WEEK + 0.5):
        with pytest.raises(ValueError):
            hw.demand(bad)


# 6 ------------------------------------------------------------------------------------------
def test_initial_state_from_config():
    hw = HoltWinters.from_config(CFG, mu=300.0)
    assert hw.level == 7 * 300.0 and hw.trend == 0.0 and hw.mad == 0.0 and hw.m == 52 and hw.n == 0
    s = DEFAULT.demand.s_m
    # week w is assigned to the month of its middle day 7w + 4: week 0 → January, week 4 (days 29–35,
    # Feb 1 is day 31) → February, week 51 (days 358–364) → December
    assert (hw._season[0], hw._season[4], hw._season[51]) == (s[0], s[1], s[11])
    # at κ ≠ 1 the coefficients are the scaled indices (4.3)
    half = replace(CFG, demand=replace(CFG.demand, kappa=0.5))
    assert initial_season(half)[0] == pytest.approx(1 + 0.5 * (s[0] - 1))
    assert initial_season(CFG).shape == (52,)


# 7 ------------------------------------------------------------------------------------------
def test_invalid_input():
    with pytest.raises(ValueError, match="not set"):
        HoltWinters.from_config(DEFAULT, mu=300.0)                 # a, b, g are None by default
    for kw in (dict(a=0.0), dict(b=1.0), dict(g=-0.1), dict(omega=1.0), dict(season=[1.0]),
               dict(season=[1.0, 0.0]), dict(level=0.0), dict(mad=-1.0)):
        with pytest.raises(ValueError):
            _toy(**kw)
    with pytest.raises(ValueError):
        _toy().update(-1)
    with pytest.raises(ForecastError):                             # trend drives the level to ≤ 0
        _toy(level=10.0, trend=-20.0).update(0.0)


# 8 ------------------------------------------------------------------------------------------
def test_does_not_mutate_input_season():
    season = np.array([1.2, 0.8])
    hw = _toy(season=season)
    hw.update(132)
    assert list(season) == [1.2, 0.8]


# 9 ------------------------------------------------------------------------------------------
def test_tracks_simulated_weekly_demand():
    """Behavioural check on the model's own demand: unbiased forecast, σ_w close to the true error sd.

    Region 0, weekly sums of the NB demand path over 6 years (days beyond whole weeks are dropped).
    Bounds are loose on purpose: they catch a broken recursion, not a mistuned smoothing constant.
    """
    cfg = replace(CFG, horizon=replace(CFG.horizon, T=6 * 364 + 365, T_w=365))
    paths = build_inputs(cfg, Streams(cfg.random.base_seed, 0))
    weekly = paths.demand[0, : (cfg.horizon.T // 7) * 7].reshape(-1, 7).sum(axis=1)
    hw = HoltWinters.from_config(cfg, mu=cfg.demand.mu[0])
    warm = 52
    err, y_hat, sigma = [], [], []
    for t, y in enumerate(weekly):
        pred = hw.update(y)
        if t >= warm:
            err.append(y - pred)
            y_hat.append(pred)
            sigma.append(hw.sigma_w)
    err, y_hat = np.array(err), np.array(y_hat)
    se = err.std(ddof=1) / np.sqrt(len(err))
    assert abs(err.mean()) < 4 * se                                  # no systematic bias
    assert np.mean(np.abs(err) / y_hat) < 0.15                       # weekly CV ≈ 0.3/√7 ≈ 0.11
    assert 0.7 < np.mean(sigma) / err.std(ddof=1) < 1.4              # (4.21): σ_w ≈ sd of the error
