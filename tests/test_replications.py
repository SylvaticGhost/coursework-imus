"""Replications and their confidence intervals (`experiment/replications.py`, TEST_PLAN "test_replications")."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from src.config import DEFAULT
from src.experiment.policies import make_policy, with_theta
from src.experiment.replications import (Sample, daily_network_on_hand, run_replications, summarize)
from src.stats.recorder import Recorder
from src.run import simulate

SHORT = replace(DEFAULT, horizon=replace(DEFAULT.horizon, T=730, T_w=100),
                push=replace(DEFAULT.push, k=0.0), pull=replace(DEFAULT.pull, f=1.2))


# 1 ------------------------------------------------------------------------------------------
def test_summary_by_hand():
    s = summarize([1.0, 2.0, 3.0, 4.0])
    assert s.mean == 2.5 and s.n == 4
    assert s.sd == pytest.approx(math.sqrt(5 / 3))
    assert s.half_width == pytest.approx(stats.t.ppf(0.975, 3) * math.sqrt(5 / 3) / 2)   # 2.0542
    lo, hi = s.interval
    assert (lo + hi) / 2 == pytest.approx(2.5)
    one = summarize([7.0])
    assert one.mean == 7.0 and math.isnan(one.sd) and math.isnan(one.half_width)
    assert summarize([1, 2, 3], level=0.5).half_width < summarize([1, 2, 3]).half_width
    with pytest.raises(ValueError):
        summarize([])


# 2 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("policy", ["push", "pull"])
def test_parallel_run_equals_serial_run(policy):
    serial = run_replications(SHORT, policy, 3, workers=1)
    parallel = run_replications(SHORT, policy, 3, workers=2)
    assert serial.results == parallel.results
    assert len(serial.results) == 3 and serial.policy == policy


# 3 ------------------------------------------------------------------------------------------
def test_replication_numbers_select_the_streams():
    two = run_replications(SHORT, "push", 2)
    shifted = run_replications(SHORT, "push", 1, rep_offset=1)
    assert shifted.results[0] == two.results[1] and shifted.rep_offset == 1
    assert two.results[0] != two.results[1]                      # independent replications


def test_policies_see_the_same_demand_on_the_same_replication():
    push, pull = (run_replications(SHORT, p, 2) for p in ("push", "pull"))
    assert [r.demand for r in push.results] == [r.demand for r in pull.results]    # common random numbers


# 4 ------------------------------------------------------------------------------------------
def test_sample_summary_uses_result_fields_and_functions():
    sample = run_replications(SHORT, "push", 3)
    betas = [r.beta for r in sample.results]
    assert sample.summary("beta").mean == pytest.approx(np.mean(betas))
    assert sample.summary(lambda r: r.beta_region[2]).mean == pytest.approx(
        np.mean([r.beta_region[2] for r in sample.results]))
    assert isinstance(sample, Sample)
    with pytest.raises(AttributeError):
        sample.summary("no_such_metric")


# 5 ------------------------------------------------------------------------------------------
def test_daily_series_shape_and_workers():
    series = daily_network_on_hand(SHORT, "pull", 2)
    assert series.shape == (2, SHORT.horizon.T)
    rec = Recorder(SHORT.horizon.T, SHORT.N)
    simulate(SHORT, make_policy(SHORT, "pull"), rep=1, recorder=rec)
    assert np.array_equal(series[1], rec.on_hand_network)
    assert np.array_equal(series, daily_network_on_hand(SHORT, "pull", 2, workers=2))


# 6 ------------------------------------------------------------------------------------------
def test_validation():
    with pytest.raises(ValueError):
        run_replications(SHORT, "push", 0)
    with pytest.raises(ValueError):
        run_replications(SHORT, "push", 1, rep_offset=-1)
    with pytest.raises(ValueError):
        run_replications(SHORT, "push", 1, workers=0)
    with pytest.raises(ValueError, match="unknown policy"):
        run_replications(SHORT, "order-mean", 1)
    with pytest.raises(ValueError):                              # θ not set: fails before any process starts
        run_replications(with_theta(SHORT, "pull", None), "pull", 1)
    with pytest.raises(ValueError):
        daily_network_on_hand(SHORT, "push", 0)
