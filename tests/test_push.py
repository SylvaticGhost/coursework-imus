"""Push policy (report (4.20)–(4.23), TEST_PLAN "test_push").

a, b, g are not tuned yet (`tune-hw` is step 4), so the tests fix them explicitly. Expected s and S
come from an independent script (own calendar, own D̂(H), no code shared with the module); the
Lc_moments values are the analytic E[L_c] = 110.3767 and σ[L_c] = 7.3145 of (section 4.2).
"""

from dataclasses import replace

import pytest

from src.config import DEFAULT
from src.forecast.holt_winters import HoltWinters
from src.model.nodes import CentralWarehouse, Warehouse
from src.policies.push import Push, reorder_levels
from src.run import run_replication

K = 2.0
CFG = replace(DEFAULT, push=replace(DEFAULT.push, a=0.2, b=0.05, g=0.1, k=K))
SOUTH_FLORIDA, ATLANTA = 0, 1


def _node(policy, index):
    node = CentralWarehouse(0) if index is None else Warehouse(index, 0)
    policy.init_node(node, CFG)
    return node


# 1 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index, expected", [
    (ATLANTA, (2098, 3934)),            # μ = 298, L̄ = 1, σ_L = 0
    (SOUTH_FLORIDA, (2508, 4356)),      # μ = 300, L̄ = 1.5, σ_L = 0.5
    (None, (106817, 112318)),           # CW: μ = 893, L̄ = 110.38, σ_L = 7.31
])
def test_initial_levels(index, expected):
    node = _node(Push(CFG), index)
    assert (node.state["s"], node.state["S"]) == expected


# 2 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index, expected", [
    (ATLANTA, (2365, 4201)),
    (SOUTH_FLORIDA, (2626, 4474)),
    (None, (106862, 112362)),
])
def test_reorder_levels_with_forecast_error(index, expected):
    """MAD = 100 (σ_w = 125) adds the safety stock k·σ_(L+R) of (4.21)."""
    st = _node(Push(CFG), index).state
    st["hw"].mad = 100.0
    assert reorder_levels(st["hw"], st["L_mean"], st["L_sd"], st["R"], K) == expected
    s0, S0 = reorder_levels(st["hw"], st["L_mean"], st["L_sd"], st["R"], 0.0)   # k = 0: no safety stock
    assert s0 == round(st["hw"].demand(st["L_mean"] + st["R"])) < expected[0]
    assert abs((S0 - s0) - st["hw"].demand(st["R"])) <= 1                       # S − s = D̂(R) up to rounding


# 3 ------------------------------------------------------------------------------------------
def test_order_quantity_rule():
    policy = Push(CFG)                                            # Atlanta: s = 2098, S = 3934
    node = _node(policy, ATLANTA)
    node.on_hand = 2097
    assert policy.order_qty(node, 0) == 3934 - 2097              # IP < s → S − IP
    node.on_hand = 2098
    assert policy.order_qty(node, 0) == 0                        # IP = s → no order
    node.on_hand = 3000
    assert policy.order_qty(node, 0) == 0
    node.on_hand, node.in_transit = 1000, 1097                    # IP counts goods in transit (4.10)
    assert node.IP == 2097 and policy.order_qty(node, 0) == 1837
    cw = _node(policy, None)
    cw.on_hand, cw.in_transit = 100, 200                          # IP = 300 (4.11)
    assert policy.order_qty(cw, 0) == 112318 - 300


# 4 ------------------------------------------------------------------------------------------
def test_weekly_update_timing_and_observation():
    policy = Push(CFG)
    node = _node(policy, ATLANTA)
    twin = HoltWinters.from_config(CFG, CFG.demand.mu[ATLANTA])
    node.sales = 40                                               # day 0 is already sold when CONTROL runs
    policy.control_update(node, 0)
    assert node.state["hw"].n == 0 and node.state["sales_mark"] == 40
    for d in range(1, 7):                                         # not an update day
        node.sales += 100
        policy.control_update(node, d)
        assert node.state["hw"].n == 0
    node.sales += 60                                              # day 7: sales 40 + 600 + 60 = 700 → y = 660
    policy.control_update(node, 7)
    twin.update(660)
    st = node.state
    assert st["hw"].n == 1 and st["hw"].level == twin.level and st["sales_mark"] == 700
    assert (st["s"], st["S"]) == reorder_levels(twin, st["L_mean"], st["L_sd"], st["R"], K)
    node.sales += 500
    policy.control_update(node, 8)
    assert st["hw"].n == 1
    node.sales += 200
    policy.control_update(node, 14)                               # sales 1400 → y = 700 (500 + 200)
    twin.update(700)
    assert st["hw"].n == 2 and st["hw"].level == twin.level and st["sales_mark"] == 1400


# 5 ------------------------------------------------------------------------------------------
def test_cw_forecasts_regional_orders():
    policy = Push(CFG)
    cw = _node(policy, None)
    regions = [_node(policy, i) for i in range(4)]
    twin = HoltWinters.from_config(CFG, sum(CFG.demand.mu))
    policy.control_update(cw, 0)
    total = 0
    for r in regions:
        r.on_hand = 1000                                          # IP < s: every region orders S − IP
        total += policy.order_qty(r, 0)
    assert total > 0
    policy.order_qty(cw, 0)                                       # the CW's own order is not counted
    for d in range(1, 7):
        policy.control_update(cw, d)
        assert cw.state["hw"].n == 0
    policy.control_update(cw, 7)
    twin.update(total)
    assert cw.state["hw"].n == 1 and cw.state["hw"].level == twin.level
    policy.control_update(cw, 14)                                 # the accumulator was reset: y = 0
    twin.update(0)
    assert cw.state["hw"].level == twin.level


# 6 ------------------------------------------------------------------------------------------
def test_parameters_and_review_periods():
    for name in ("a", "b", "g", "k"):
        cfg = replace(CFG, push=replace(CFG.push, **{name: None}))
        with pytest.raises(ValueError, match=name):
            Push(cfg)
    policy = Push(CFG)
    assert policy.review_period(CentralWarehouse(0)) == CFG.push.R_c == 7
    assert policy.review_period(Warehouse(0, 0)) == CFG.push.R_r == 7


# 7 ------------------------------------------------------------------------------------------
def test_fill_rate_grows_with_safety_factor():
    """Sanity on common random numbers: the same inputs, only k changes."""
    beta = []
    for k in (0.0, 1.0, 2.0, 3.0):
        cfg = replace(CFG, push=replace(CFG.push, k=k))
        res = run_replication(cfg, Push(cfg), rep=0)
        assert 0.0 <= res.beta <= 1.0
        beta.append(res.beta)
    assert beta == sorted(beta) and beta[-1] > beta[0] + 0.02
