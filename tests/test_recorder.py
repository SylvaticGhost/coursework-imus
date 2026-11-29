"""Opt-in daily trace (`stats/recorder.py`, TEST_PLAN "test_recorder").

The recorder must not change a run, and its series must agree with the criteria of the collector
((4.32)–(4.34)) and with the input demand, recomputed independently.
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT
from src.experiment.policies import make_policy, with_theta
from src.inputs.paths import build_inputs
from src.model.network import initial_state
from src.plots import read_columns
from src.rng import Streams
from src.run import run_replication, simulate
from src.stats.recorder import Recorder

SHORT = replace(DEFAULT, horizon=replace(DEFAULT.horizon, T=730, T_w=100))
THETA = {"push": 0.0, "pull": 1.2}


def _run(policy, rep=0):
    cfg = with_theta(SHORT, policy, THETA[policy])
    paths = build_inputs(cfg, Streams(cfg.random.base_seed, rep))
    rec = Recorder(cfg.horizon.T, cfg.N)
    net = simulate(cfg, make_policy(cfg, policy), rep, paths, recorder=rec)
    return cfg, paths, rec, net


# 1 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("policy", ["push", "pull"])
def test_recorder_does_not_change_the_run(policy):
    cfg = with_theta(SHORT, policy, THETA[policy])
    plain = run_replication(cfg, make_policy(cfg, policy), rep=0)
    traced = run_replication(cfg, make_policy(cfg, policy), rep=0, recorder=Recorder(cfg.horizon.T, cfg.N))
    assert plain == traced


# 2 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("policy", ["push", "pull"])
def test_series_agree_with_the_criteria(policy):
    cfg, paths, rec, net = _run(policy)
    from src.stats.metrics import compute
    res = compute(net.collector)
    T_w = cfg.horizon.T_w
    k = slice(T_w, None)
    assert res.days == cfg.horizon.T - T_w
    assert rec.on_hand_network[k].mean() == pytest.approx(res.I_mean, abs=1e-9)    # (4.33)
    assert rec.in_transit_network[k].mean() == pytest.approx(res.I_tr, abs=1e-9)   # (4.34)
    assert rec.lost[:, k].sum() == res.lost
    assert (rec.sales[:, k].sum() + rec.lost[:, k].sum()) == res.demand
    assert rec.sales[:, k].sum() / res.demand == pytest.approx(res.beta, abs=1e-12)   # (4.32)
    assert rec.cw_orders[k].sum() == res.n_orders_cw
    assert rec.cw_orders.sum() == net.cw.n_orders


# 3 ------------------------------------------------------------------------------------------
def test_daily_sales_and_losses_split_the_input_demand():
    cfg, paths, rec, _ = _run("push", rep=1)
    assert np.array_equal(rec.sales + rec.lost, paths.demand)                     # every region, every day
    stock0 = initial_state(cfg, paths)[0]
    for i in range(cfg.N):
        assert rec.sales[i, 0] == min(paths.demand[i, 0], stock0[i])
    assert (rec.on_hand >= 0).all() and (rec.in_transit >= 0).all()


# 4 ------------------------------------------------------------------------------------------
def test_pull_snapshot_traces_the_buffers():
    cfg, _, rec, _ = _run("pull")
    assert rec.extra["B_cw"][0] == 139128 and rec.extra["B_r0"][0] == 1143    # initial buffers, f = 1.2
    for key in ("B_cw", "zone_cw", *(f"B_r{i}" for i in range(cfg.N)), *(f"zone_r{i}" for i in range(cfg.N))):
        assert not np.isnan(rec.extra[key]).any()
    assert set(np.unique(rec.extra["zone_cw"])) <= {0.0, 1.0, 2.0}
    assert (rec.extra["B_r0"] >= 953).all()                                  # B_min of region 0 (South Florida)
    _, _, push_rec, _ = _run("push")
    assert push_rec.extra == {}                                              # push has nothing to trace


# 5 ------------------------------------------------------------------------------------------
def test_csv_round_trip(tmp_path):
    cfg, _, rec, _ = _run("pull")
    path = tmp_path / "daily_state.csv"
    rec.to_csv(path)
    cols = read_columns(path)
    assert len(cols["day"]) == cfg.horizon.T and cols["day"][-1] == cfg.horizon.T - 1
    assert np.array_equal(cols["on_hand_cw"], rec.on_hand_cw)
    assert np.array_equal(cols["lost_r2"], rec.lost[2])
    assert np.array_equal(cols["B_cw"], rec.extra["B_cw"])
    assert set(rec.columns()) == set(cols) - {"day"}
