"""Limit cases, monotonicity, common random numbers and Little's law (report chapter 6, TEST_PLAN
"test_limits"). Full horizon, few replications from the verification streams (`VerifyParams.rep_offset`).
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT
from src.experiment.policies import make_policy, with_theta
from src.experiment.verify import _run_job
from src.inputs.leadtime import sample_Lc
from src.rng import Streams
from src.run import simulate

V = DEFAULT.verify
REPS = [V.rep_offset + r for r in range(2)]
BASE = with_theta(with_theta(DEFAULT, "push", 0.0), "pull", 1.0)


def _runs(cfg, kind, reps=REPS):
    return [_run_job((cfg, kind, rep)) for rep in reps]


def _beta(runs):
    return float(np.mean([r.result.beta for r in runs]))


# 1 ------------------------------------------------------------------------------------------
def test_large_safety_stock_or_buffer_gives_full_service():
    assert _beta(_runs(with_theta(BASE, "push", V.k_high), "push")) > 0.999
    frozen = replace(BASE, pull=replace(BASE.pull, f=V.f_high, dbm_enabled=False))
    assert _beta(_runs(frozen, "pull")) > 0.999


# 2 ------------------------------------------------------------------------------------------
def test_no_replenishment_gives_zero_service():
    runs = _runs(BASE, "zero")
    assert all(r.result.beta == 0.0 and r.result.lost == r.result.demand > 0 for r in runs)
    assert all(r.result.I_tr == 0.0 for r in runs)


# 3 ------------------------------------------------------------------------------------------
def test_push_criteria_grow_with_k_on_common_random_numbers():
    grid = (-1.5, -0.5, 0.5, 1.5)
    reps = [V.rep_offset + r for r in range(3)]
    beta, I = [], []
    for k in grid:
        runs = _runs(with_theta(BASE, "push", k), "push", reps)
        beta.append(_beta(runs))
        I.append(np.mean([r.result.I_mean for r in runs]))
    assert all(np.diff(beta) > 0) and all(np.diff(I) > 0)


# 4 ------------------------------------------------------------------------------------------
def test_both_policies_consume_the_same_inputs():
    nets = {p: simulate(BASE, make_policy(BASE, p), rep=REPS[0]) for p in ("push", "pull")}
    a, b = nets["push"], nets["pull"]
    for name in ("demand", "Lc", "Lr", "init_residual"):
        assert np.array_equal(getattr(a.paths, name), getattr(b.paths, name))
    assert [r.demand_total for r in a.regions] == [r.demand_total for r in b.regions]


# 5 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("policy", ["push", "pull"])
def test_littles_law_for_the_in_transit_stock(policy):
    """Ī_tr ≈ λ·E[⌈L_c⌉] + Σ λ_i·E[L_r,i] (6.1) within 2 %."""
    runs = _runs(BASE, policy)
    E_ceil = float(np.ceil(sample_Lc(Streams(DEFAULT.random.base_seed, 10 ** 6), DEFAULT.leadtime,
                                     V.n_Lc_samples // 10)).mean())
    lam_i = np.mean([r.sales_region for r in runs], axis=0)
    estimate = lam_i.sum() * E_ceil + float(np.dot(lam_i, [DEFAULT.delivery.mean(i) for i in range(DEFAULT.N)]))
    I_tr = float(np.mean([r.result.I_tr for r in runs]))
    assert abs(I_tr - estimate) / estimate < 0.02


# 6 ------------------------------------------------------------------------------------------
def test_dbm_switch_freezes_the_buffers():
    cfg = replace(BASE, pull=replace(BASE.pull, f=1.2, dbm_enabled=False))
    net = simulate(cfg, make_policy(cfg, "pull"), rep=REPS[0])
    pol = make_policy(cfg, "pull")
    for node in (net.cw, *net.regions):
        ref = type(node)(0) if node.is_central else type(node)(node.index, 0)
        pol.init_node(ref, cfg)
        assert node.state["dbm"].B == ref.state["dbm"].B
