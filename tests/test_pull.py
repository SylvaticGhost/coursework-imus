"""Pull policy with static buffers (report (4.26)–(4.28), TEST_PLAN "test_pull").

The tests fix f = 1.2. Expected d_max and B come from an
independent script (own calendar, exact decimal arithmetic, own window sum, no code shared with the
module). T_rep = ⌈1 + E[L_r]⌉: 2 days (Atlanta), 3 days (South Florida); ⌈7 + 110.3767⌉ = 118 days (CW).
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT
from src.model.nodes import CentralWarehouse, Warehouse
from src.policies.pull import Pull, buffer_size, d_max
from src.run import simulate

F = 1.2
CFG = replace(DEFAULT, pull=replace(DEFAULT.pull, f=F))
SOUTH_FLORIDA, ATLANTA = 0, 1


def _node(policy, index):
    node = CentralWarehouse(0) if index is None else Warehouse(index, 0)
    policy.init_node(node, CFG)
    return node


# 1 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index, d_exp, B", [
    (ATLANTA, 378.46, 909),                    # December, 1.27·298; B = ⌈1.2·756.92⌉
    (SOUTH_FLORIDA, 381.0, 1372),              # T_rep = 3: ⌈1.2·1143⌉
    (None, 987.2947457627123, 139801),         # CW: 118-day window over Σμ
])
def test_initial_buffers(index, d_exp, B):
    policy = Pull(CFG)
    node = _node(policy, index)
    assert node.state["B"] == B
    mu = policy._mu.sum(axis=0) if index is None else policy._mu[index]
    T_rep = CFG.T_rep_cw if index is None else CFG.T_rep_region(index)
    assert d_max(mu, T_rep) == pytest.approx(d_exp, rel=1e-12)


# 2 ------------------------------------------------------------------------------------------
def test_d_max_window():
    assert d_max(np.full(365, 7.0), 3) == pytest.approx(7.0)           # flat demand
    mu = np.zeros(365)
    mu[10], mu[11] = 100.0, 200.0
    assert d_max(mu, 3) == pytest.approx((100 + 200) / 3)              # whole-day window
    assert d_max(mu, 2.0) == pytest.approx(150.0)
    mu = np.zeros(365)
    mu[364], mu[0] = 50.0, 70.0
    assert d_max(mu, 2.0) == pytest.approx(60.0)                       # the window wraps around the year end
    assert d_max(np.arange(365.0), 1.0) == 364.0
    assert d_max(np.full(365, 3.0), 800.0) == pytest.approx(3.0)       # window longer than the year


def test_buffer_size_rounds_up():
    mu = np.full(365, 10.0)
    assert buffer_size(mu, 3, 1.0) == 30                               # exactly 30: no spurious +1
    assert buffer_size(mu, 3, 1.1) == 33                               # 1.1·30 = 33 (float 33.000…04)
    assert buffer_size(mu, 3, 1.05) == 32                              # 31.5 → 32
    assert buffer_size(mu, 3, 0.9) == 27                               # f < 1 is admissible
    with pytest.raises(ValueError):
        d_max(mu, 2.5)                                                 # T_rep must be whole days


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
    assert policy.order_qty(cw, 0) == 139801 - 100_000


# 4 ------------------------------------------------------------------------------------------
def test_parameters_and_review_periods():
    with pytest.raises(ValueError, match="f"):
        Pull(DEFAULT)                                                  # f is None
    with pytest.raises(ValueError, match="f"):
        replace(DEFAULT.pull, f=0.0)                                   # f must be positive
    policy = Pull(CFG)
    assert policy.review_period(Warehouse(0, 0)) == 1                  # regions order every day
    assert policy.review_period(CentralWarehouse(0)) == CFG.R_c == 7   # the CW weekly


# 5 ------------------------------------------------------------------------------------------
class _Traced(Pull):
    """Records the buffer of every node at the CONTROL phase."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.trace = {}

    def control_update(self, node, k):
        super().control_update(node, k)
        self.trace.setdefault(node.index, []).append(node.state["B"])


def test_buffers_are_static_on_a_full_run():
    policy = _Traced(CFG)
    simulate(CFG, policy, rep=0, check=True)                           # InvariantError on any violation
    assert set(policy.trace) == {None, 0, 1, 2, 3}
    for series in policy.trace.values():
        assert len(series) == CFG.horizon.T
        assert len(set(series)) == 1                                   # the buffer never changes
