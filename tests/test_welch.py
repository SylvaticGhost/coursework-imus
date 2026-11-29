"""Welch's procedure for the warm-up length (`experiment/welch.py`, TEST_PLAN "test_welch")."""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT, WelchParams
from src.experiment.welch import (Settling, WelchResult, moving_average, recommended_warmup,
                                  settling_day, welch, welch_policy)

SHORT = replace(DEFAULT, horizon=replace(DEFAULT.horizon, T=730, T_w=100),
                welch=WelchParams(n_rep=2, half_window=30, tol=0.1))


# 1 ------------------------------------------------------------------------------------------
def test_moving_average_by_hand():
    y = np.arange(1.0, 8.0)                                     # 1 … 7
    assert list(moving_average(y, 1)) == [1, 2, 3, 4, 5, 6]     # first value: the window shrinks to one point
    assert list(moving_average(y, 2)) == [1, 2, 3, 4, 5]        # i = 1: (1+2+3)/3, i = 2: (1+…+5)/5
    assert len(moving_average(np.ones(100), 10)) == 90          # the last h days have no value
    with pytest.raises(ValueError):
        moving_average(y, 7)
    with pytest.raises(ValueError):
        moving_average(y, 0)


# 2 ------------------------------------------------------------------------------------------
def test_settling_day_on_synthetic_series():
    i = np.arange(1000)
    transient = 100 + 200 * np.exp(-i / 30)                     # inside ±5 % of 100 once 200·e^(−i/30) ≤ 5
    status, day, level = settling_day(transient, 0.05)
    assert status is Settling.SETTLED and day == 111 and level == pytest.approx(100, rel=1e-6)
    status, day, _ = settling_day(np.full(1000, 50.0), 0.05)
    assert (status, day) == (Settling.SETTLED, 0)
    status, day, _ = settling_day(i.astype(float), 0.05)        # a trend never settles
    assert (status, day) == (Settling.NOT_SETTLED, None)


# 3 ------------------------------------------------------------------------------------------
def test_recommended_warmup_rounds_up_to_weeks():
    def res(policy, status, day):
        return WelchResult(policy, 0.0, np.zeros(2), np.zeros(1), status, day, 1.0)

    a, b = res("push", Settling.SETTLED, 10), res("pull", Settling.SETTLED, 15)
    assert recommended_warmup([a, b]) == 21
    assert recommended_warmup([res("push", Settling.SETTLED, 14)]) == 14
    assert recommended_warmup([a, res("pull", Settling.NOT_SETTLED, None)]) is None


# 4 ------------------------------------------------------------------------------------------
def test_welch_on_the_model():
    r = welch_policy(SHORT, "push")
    T, h = SHORT.horizon.T, SHORT.welch.half_window
    assert (len(r.mean_series), len(r.smoothed)) == (T, T - h)
    assert r.theta == SHORT.welch.k_mid and r.policy == "push"
    assert r.settling in Settling and (r.settle_day is None) == (r.settling is Settling.NOT_SETTLED)
    again = welch_policy(SHORT, "push", workers=2)               # workers do not change the numbers
    assert np.array_equal(again.mean_series, r.mean_series) and again.settle_day == r.settle_day
    assert welch_policy(SHORT, "pull").theta == SHORT.welch.f_mid
    assert [x.policy for x in welch(SHORT, policies=("push", "pull"))] == ["push", "pull"]


def test_welch_uses_its_own_pilot_streams():
    other = replace(SHORT, welch=replace(SHORT.welch, rep_offset=3000))
    a, b = welch_policy(SHORT, "push"), welch_policy(other, "push")
    assert not np.array_equal(a.mean_series, b.mean_series)


# 5 ------------------------------------------------------------------------------------------
def test_parameter_validation():
    for bad in (dict(n_rep=0), dict(rep_offset=-1), dict(half_window=0), dict(tol=0.0), dict(f_mid=0.9)):
        with pytest.raises(ValueError):
            WelchParams(**bad)
