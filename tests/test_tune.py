"""Choice of the Holt–Winters constants (report section 4.4, TEST_PLAN "test_tune").

The weekly series and the error criterion are checked against hand values; the optimiser against the
criterion itself (no worse than reference points) and against the defaults stored in `PushParams`.
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT, TuneParams
from src.forecast.holt_winters import HoltWinters
from src.forecast.tune import mean_squared_error, tune_hw, weekly_series
from src.inputs.paths import build_inputs
from src.rng import Streams


# 1 ------------------------------------------------------------------------------------------
def test_weekly_series_alignment_and_pilot_streams():
    y, mu = weekly_series(DEFAULT)
    t = DEFAULT.tune
    assert y.shape == (t.n_rep * DEFAULT.N, (DEFAULT.horizon.T - 1) // 7) == (20, 312)
    assert list(mu[:4]) == list(DEFAULT.demand.mu) and list(mu[4:8]) == list(DEFAULT.demand.mu)
    pilot = build_inputs(DEFAULT, Streams(DEFAULT.random.base_seed, t.rep_offset + 1)).demand
    for i in range(DEFAULT.N):
        row = y[DEFAULT.N + i]                                       # second pilot replication, region i
        assert row[0] == pilot[i, 1:8].sum() and row[1] == pilot[i, 8:15].sum()   # week w = days 7w+1 … 7w+7
        assert row[-1] == pilot[i, 2178:2185].sum()
    experiment = build_inputs(DEFAULT, Streams(DEFAULT.random.base_seed, 1)).demand
    assert not np.array_equal(experiment[0, 1:8], pilot[0, 1:8])        # pilot ≠ experiment replication


# 2 ------------------------------------------------------------------------------------------
def test_mean_squared_error_by_hand():
    # week 0: ŷ = 7·300·0.88 = 1848 (January index), errors 152 and −148
    y = np.array([[2000.0], [1700.0]])
    mu = np.array([300.0, 300.0])
    assert mean_squared_error(DEFAULT, y, mu, 0.2, 0.05, 0.1) == pytest.approx((152 ** 2 + 148 ** 2) / 2)
    # a series equal to the initial forecast has no error for any constants
    hw = HoltWinters.from_config(DEFAULT, 300.0)
    exact = np.array([[hw.forecast(h) for h in range(1, 53)]])
    assert mean_squared_error(DEFAULT, exact, np.array([300.0]), 0.2, 0.05, 0.1) == pytest.approx(0, abs=1e-12)


# 3 ------------------------------------------------------------------------------------------
def test_error_is_flat_in_g_within_the_first_year():
    """Seasonal coefficients are first used after m = 52 weeks: one year cannot identify g."""
    y, mu = weekly_series(DEFAULT)
    first = [mean_squared_error(DEFAULT, y[:, :52], mu, 0.1, 0.05, g) for g in (0.01, 0.2, 0.9)]
    assert first[0] == first[1] == first[2]
    full = [mean_squared_error(DEFAULT, y, mu, 0.1, 0.05, g) for g in (0.01, 0.9)]
    assert full[0] < full[1]                                            # the whole horizon does


# 4 ------------------------------------------------------------------------------------------
def test_tuning_is_no_worse_than_reference_points():
    cfg = replace(DEFAULT, tune=replace(DEFAULT.tune, n_rep=2))
    res = tune_hw(cfg)
    lo, hi = cfg.tune.bounds
    assert all(lo <= v <= hi for v in (res.a, res.b, res.g))
    y, mu = weekly_series(cfg)
    assert res.mse == pytest.approx(mean_squared_error(cfg, y, mu, res.a, res.b, res.g))
    assert (res.n_series, res.n_weeks) == (8, 312) and res.n_evals > 0
    for ref in ((0.2, 0.05, 0.1), (0.5, 0.5, 0.5), (0.01, 0.01, 0.01), (lo, lo, lo), (hi, hi, hi)):
        assert res.mse <= mean_squared_error(cfg, y, mu, *ref)
    assert res == tune_hw(cfg)                                          # deterministic


# 5 ------------------------------------------------------------------------------------------
def test_defaults_are_the_tuning_result():
    res = tune_hw(DEFAULT)
    p = DEFAULT.push
    assert (p.a, p.b, p.g) == (0.001, 0.001, 0.048)
    assert (res.a, res.b) == (pytest.approx(0.001), pytest.approx(0.001))
    assert res.g == pytest.approx(0.048, abs=0.001)
    assert set(res.at_bound) == {"a", "b"}                              # stationary demand: slow level and trend


# 6 ------------------------------------------------------------------------------------------
def test_parameter_validation():
    for bad in (dict(n_rep=0), dict(rep_offset=-1), dict(grid_points=1),
                dict(bounds=(0.0, 0.5)), dict(bounds=(0.5, 0.5)), dict(bounds=(0.1, 1.0))):
        with pytest.raises(ValueError):
            TuneParams(**bad)
