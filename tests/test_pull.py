"""Pull policy (report (4.26)–(4.28), TEST_PLAN "test_pull"); zones and the DBM rule are in test_dbm.py.

f is not calibrated yet (step 4), so the tests fix it. Expected d_max, B_0 and B_min come from an
independent script (own calendar, exact decimal arithmetic, own window sum, no code shared with the
module). T_rep: 2 days (Atlanta), 2.5 days (South Florida), 7 + 110.3767 = 117.3767 days (CW).
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT
from src.model.nodes import CentralWarehouse, Warehouse
from src.policies.pull import Pull, buffer_sizes, cw_allowance, d_max
from src.run import simulate

F = 1.2
CFG = replace(DEFAULT, pull=replace(DEFAULT.pull, f=F))
SOUTH_FLORIDA, ATLANTA = 0, 1


def _node(policy, index):
    node = CentralWarehouse(0) if index is None else Warehouse(index, 0)
    policy.init_node(node, CFG)
    return node


# 1 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index, d_exp, B0, B_min", [
    (ATLANTA, 378.46, 909, 757),               # December, 1.27·298; B_0 = ⌈1.2·756.92⌉
    (SOUTH_FLORIDA, 381.0, 1143, 953),         # T_rep = 2.5: ⌈1.2·952.5⌉, ⌈952.5⌉
    (None, 987.7559401357453, 139128, 115940),  # CW: 117.38-day window over Σμ
])
def test_initial_buffers(index, d_exp, B0, B_min):
    policy = Pull(CFG)
    node = _node(policy, index)
    bm = node.state["dbm"]
    assert (bm.B, bm.B_min) == (B0, B_min)
    mu = policy._mu.sum(axis=0) if index is None else policy._mu[index]
    T_rep = CFG.T_rep_cw if index is None else CFG.T_rep_region(index)
    assert d_max(mu, T_rep) == pytest.approx(d_exp, rel=1e-12)
    assert bm.W == (CFG.W_cw if index is None else CFG.W_region(index))


# 2 ------------------------------------------------------------------------------------------
def test_d_max_window():
    assert d_max(np.full(365, 7.0), 2.5) == pytest.approx(7.0)         # flat demand
    mu = np.zeros(365)
    mu[10], mu[11] = 100.0, 200.0
    assert d_max(mu, 2.5) == pytest.approx((100 + 200 + 0.5 * 0) / 2.5)   # whole days plus half of the next
    assert d_max(mu, 2.0) == pytest.approx(150.0)
    mu = np.zeros(365)
    mu[364], mu[0] = 50.0, 70.0
    assert d_max(mu, 2.0) == pytest.approx(60.0)                       # the window wraps around the year end
    assert d_max(np.arange(365.0), 1.0) == 364.0
    assert d_max(np.full(365, 3.0), 800.0) == pytest.approx(3.0)       # window longer than the year


def test_buffer_sizes_round_up():
    mu = np.full(365, 10.0)
    assert buffer_sizes(CFG, mu, 2.5, 1.0) == (25, 25)                 # exactly 25: no spurious +1
    assert buffer_sizes(CFG, mu, 2.5, 1.04) == (26, 25)                # 1.04·25 = 26 exactly
    assert buffer_sizes(CFG, mu, 2.5, 1.05) == (27, 25)                # 26.25 → 27


# 3 ------------------------------------------------------------------------------------------
def test_order_quantity_rule():
    policy = Pull(CFG)
    node = _node(policy, ATLANTA)                                      # B = 909
    node.on_hand = 500
    assert policy.order_qty(node, 0) == 909 - 500                      # restore the position to B
    node.on_hand, node.in_transit = 200, 300                           # IP counts goods in transit (4.12)
    assert policy.order_qty(node, 0) == 409
    node.on_hand = 909
    node.in_transit = 0
    assert policy.order_qty(node, 0) == 0                              # IP = B
    node.on_hand = 1500
    assert policy.order_qty(node, 0) == 0                              # IP > B: never negative
    cw = _node(policy, None)
    cw.on_hand, cw.in_transit = 10_000, 90_000                         # IP = 100 000 (4.13)
    assert policy.order_qty(cw, 0) == 139128 - 100_000


# 4 ------------------------------------------------------------------------------------------
def test_parameters_and_review_periods():
    with pytest.raises(ValueError, match="f"):
        Pull(DEFAULT)                                                  # f is None
    policy = Pull(CFG)
    assert policy.review_period(Warehouse(0, 0)) == 1                  # regions order every day
    assert policy.review_period(CentralWarehouse(0)) == CFG.R_c == 7   # the CW weekly


# 5 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index, red_days", [(ATLANTA, 4), (None, 59)])    # θ_R·W = 3.5 and 59
def test_dbm_runs_every_day_on_every_node(index, red_days):
    policy = Pull(CFG)
    node = _node(policy, index)
    B0 = node.state["dbm"].B
    node.on_hand = 0                                                   # red every day
    for k in range(1, red_days):                                       # also on days that are no CW review day
        policy.control_update(node, k)
        assert node.state["dbm"].B == B0
    policy.control_update(node, red_days)
    assert node.state["dbm"].B == -(-4 * B0 // 3)                      # ⌈4/3·B_0⌉


# 6 ------------------------------------------------------------------------------------------
class _Traced(Pull):
    """Records (day, node, B) of every buffer value at the CONTROL phase."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.trace = {}

    def control_update(self, node, k):
        super().control_update(node, k)
        self.trace.setdefault(node.index, []).append(node.state["dbm"].B)


def test_buffers_on_a_full_run():
    policy = _Traced(CFG)
    net = simulate(CFG, policy, rep=0, check=True)                     # InvariantError on any violation
    T = CFG.horizon.T
    for index, series in policy.trace.items():
        assert len(series) == T
        node = net.cw if index is None else net.regions[index]
        bm = node.state["dbm"]
        assert min(series) >= bm.B_min
        changes = [d for d in range(1, T) if series[d] != series[d - 1]]
        gaps = np.diff(changes)
        assert (gaps > bm.W).all()                                     # cool-down: W quiet days after a change
    assert any(series[0] != series[-1] for series in policy.trace.values())
    cw = policy.trace[None]
    assert max(cw) <= cw[0]            # zones by the buffer in hand: the CW buffer no longer ratchets up


# 7 ------------------------------------------------------------------------------------------
def test_cw_allowance_by_hand():
    """A_CW(k) = ⌈d̂(k)·L̄_c⌉, d̂(k) = mean μ over days k − n + 1 … k, n = round(L̄_c), periodic year."""
    flat = np.full(365, 900.0)
    assert (cw_allowance(flat, 110.0) == 99_000).all()
    step = np.full(365, 500.0)
    step[:100] = 1000.0
    a = cw_allowance(step, 10.0)                       # n = 10
    assert a[0] == 5_500                               # days 356 … 364 (500) and day 0 (1000): mean 550
    assert a[9] == 10_000                              # days 0 … 9
    assert a[100] == 9_500                             # days 91 … 99 (1000) and day 100 (500)


def test_cw_allowance_from_config_and_only_for_the_cw():
    policy = Pull(CFG)
    mu = policy._mu.sum(axis=0)
    L = CFG.leadtime.mean_L_c
    a = policy._allowance_cw
    assert a.shape == (365,) and abs(a.mean() - mu.mean() * L) <= 1   # mean of trailing means = mean μ
    assert (a < _node(policy, None).state["dbm"].B_min).all()          # some buffer is always in hand
    cw, region = _node(policy, None), _node(policy, ATLANTA)
    for k in (0, 200, 400):
        policy.control_update(cw, k)
        policy.control_update(region, k)
        assert cw.state["allowance"] == a[k % 365] and region.state["allowance"] == 0
