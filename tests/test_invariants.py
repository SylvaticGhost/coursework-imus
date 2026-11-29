"""Balance invariants on random runs (report section 6, TEST_PLAN "test_invariants").

The model checks (4.14)–(4.16) itself while it runs (`check=True`); here the same balances are
recomputed independently from the finished network, every allocation is re-checked against (4.14),
and the run-time checker is shown to catch violations. Only the temporary "order the mean" policy
exists so far; push and pull are added to POLICIES in step 3.
"""

from dataclasses import replace

import pytest
import simpy

from src.config import DEFAULT, InitialStateParams
from src.inputs.paths import build_inputs
from src.model.invariants import InvariantError, check_daily
from src.model.network import build_network
from src.policies.order_mean import OrderMean
from src.rng import Streams
from src.run import simulate

REPS = (0, 1, 2)
SHORTAGE = replace(DEFAULT, initial=InitialStateParams(region_cover_days=0.0, cw_cover_days=0.0))
AMPLE = replace(DEFAULT, initial=InitialStateParams(region_cover_days=14.0, cw_cover_days=300.0))

# name -> (config, order scale, CW shortage expected?)
SCENARIOS = {
    "cw_shortage": (SHORTAGE, 1.4, True),      # empty CW at the start: orders exceed its stock
    "default": (DEFAULT, 1.0, True),
    "lost_sales": (DEFAULT, 0.6, None),        # under-ordering regions: heavy lost sales
    "no_shortage": (AMPLE, 1.0, False),        # CW always covers the regional orders
}


class Recording(OrderMean):
    """OrderMean that keeps every allocation call for an independent (4.14) check."""

    def __init__(self, cfg, scale):
        super().__init__(cfg, scale)
        self.calls = []

    def allocate(self, orders, cs_on_hand, regions):
        x = super().allocate(orders, cs_on_hand, regions)
        self.calls.append((dict(orders), cs_on_hand, dict(x)))
        return x


def _balances(net):
    """Independent recomputation of (4.15), (4.16), integrality and sign from final counters."""
    cw, regions = net.cw, net.regions
    for r in regions:
        assert r.initial + r.received == r.on_hand + r.sales                      # (4.15)
        assert r.demand_total == r.sales + r.lost                                 # (4.15)
        assert r.demand_total == int(net.paths.demand[r.index].sum())
    total = (cw.on_hand + cw.in_transit + sum(r.on_hand + r.in_transit + r.sales for r in regions))
    assert total == net.W0 + cw.ordered                                           # (4.16)
    for node in (cw, *regions):
        for v in (node.on_hand, node.in_transit):
            assert isinstance(v, int) and v >= 0                                  # row 4


@pytest.mark.parametrize("name", SCENARIOS)
@pytest.mark.parametrize("rep", REPS)
def test_balances_on_random_runs(name, rep):
    cfg, scale, shortage = SCENARIOS[name]
    policy = Recording(cfg, scale)
    net = simulate(cfg, policy, rep=rep, check=True)         # raises InvariantError on violation
    _balances(net)
    n_short = 0
    for orders, stock, x in policy.calls:                                         # (4.14)
        assert all(isinstance(v, int) and 0 <= v <= orders[i] for i, v in x.items())
        assert sum(x.values()) <= stock
        n_short += sum(orders.values()) > stock
    if shortage is True:
        assert n_short > 0
    elif shortage is False:
        assert n_short == 0
    if name == "lost_sales":
        assert sum(r.lost for r in net.regions) > 0


def _fresh_network():
    paths = build_inputs(DEFAULT, Streams(DEFAULT.random.base_seed, 0))
    net = build_network(simpy.Environment(), DEFAULT, OrderMean(DEFAULT), paths)
    net.env.run(until=3.95)
    return net


TAMPERS = {
    "region_stock": lambda n: setattr(n.regions[0], "on_hand", n.regions[0].on_hand + 1),
    "region_lost": lambda n: setattr(n.regions[1], "lost", n.regions[1].lost + 1),
    "cw_ordered": lambda n: setattr(n.cw, "ordered", n.cw.ordered + 1),
    "negative_stock": lambda n: setattr(n.cw, "on_hand", -1),
}


@pytest.mark.parametrize("name", TAMPERS)
def test_checker_detects_violations(name):
    net = _fresh_network()
    check_daily(net)                                         # intact state passes
    TAMPERS[name](net)
    with pytest.raises(InvariantError):
        check_daily(net)


class _Bad(OrderMean):
    def __init__(self, cfg, kind):
        super().__init__(cfg)
        self.kind = kind

    def allocate(self, orders, cs_on_hand, regions):
        i = next(iter(orders))
        if self.kind == "more_than_ordered":
            return {**orders, i: orders[i] + 1}
        if self.kind == "more_than_stock":
            return dict(orders)                          # full orders: Σx > stock on shortage days
        return {**orders, i: -1}

    def order_qty(self, node, k):
        return -5 if self.kind == "negative_order" else super().order_qty(node, k)


@pytest.mark.parametrize("kind", ["more_than_ordered", "more_than_stock", "negative", "negative_order"])
def test_bad_policy_is_rejected(kind):
    with pytest.raises(InvariantError):
        simulate(DEFAULT, _Bad(DEFAULT, kind), rep=0)
