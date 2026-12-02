"""Balance invariants on random runs (report section 5, TEST_PLAN "test_invariants").

The model checks (3.6), (Д2.6)–(Д2.7) itself while it runs (`check=True`); here the same balances are
recomputed independently from the finished network, every allocation is re-checked against (3.6),
and the run-time checker is shown to catch violations. Policies: the temporary "order the mean" and
push (a, b, g fixed, k per scenario); pull is added with `policies/pull.py`.
"""

from dataclasses import replace

import pytest
import simpy

from src.config import DEFAULT, InitialStateParams
from src.inputs.paths import build_inputs
from src.model.invariants import InvariantError, check_daily
from src.model.network import build_network
from src.policies.order_mean import OrderMean
from src.policies.pull import Pull
from src.policies.push import Push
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


# safety factor of the push policy per scenario (order-mean ignores it)
PUSH_K = {"cw_shortage": 1.0, "default": 1.65, "lost_sales": 0.0, "no_shortage": 1.65}


class _Recording:
    """Mixin: keep every allocation call for an independent (3.6) check."""

    def allocate(self, orders, cs_on_hand, regions):
        x = super().allocate(orders, cs_on_hand, regions)
        if not hasattr(self, "calls"):
            self.calls = []
        self.calls.append((dict(orders), cs_on_hand, dict(x)))
        return x


class RecordingOrderMean(_Recording, OrderMean):
    pass


class RecordingPush(_Recording, Push):
    pass


class RecordingPull(_Recording, Pull):
    pass


# a, b, g are not tuned yet (step 4): fixed values for the tests
PUSH_PARAMS = dict(a=0.2, b=0.05, g=0.1)
# buffer factor f of the pull policy per scenario (order-mean and push ignore it)
PULL_F = {"cw_shortage": 1.0, "default": 1.2, "lost_sales": 1.0, "no_shortage": 1.2}


def _make(policy, cfg, scale, k, f=1.0):
    """(config, policy) for a scenario; push and pull need their parameters set, `scale` applies to order-mean."""
    if policy == "order-mean":
        return cfg, RecordingOrderMean(cfg, scale)
    if policy == "pull":
        cfg = replace(cfg, pull=replace(cfg.pull, f=f))
        return cfg, RecordingPull(cfg)
    cfg = replace(cfg, push=replace(cfg.push, k=k, **PUSH_PARAMS))
    return cfg, RecordingPush(cfg)


def _balances(net):
    """Independent recomputation of (Д2.6), (Д2.7), integrality and sign from final counters."""
    cw, regions = net.cw, net.regions
    for r in regions:
        assert r.initial + r.received == r.on_hand + r.sales                      # (Д2.6)
        assert r.demand_total == r.sales + r.lost                                 # (Д2.6)
        assert r.demand_total == int(net.paths.demand[r.index].sum())
    total = (cw.on_hand + cw.in_transit + sum(r.on_hand + r.in_transit + r.sales for r in regions))
    assert total == net.W0 + cw.ordered                                           # (Д2.7)
    for node in (cw, *regions):
        for v in (node.on_hand, node.in_transit):
            assert isinstance(v, int) and v >= 0                                  # row 4


@pytest.mark.parametrize("policy_name", ["order-mean", "push", "pull"])
@pytest.mark.parametrize("name", SCENARIOS)
@pytest.mark.parametrize("rep", REPS)
def test_balances_on_random_runs(policy_name, name, rep):
    cfg, scale, shortage = SCENARIOS[name]
    cfg, policy = _make(policy_name, cfg, scale, PUSH_K[name], PULL_F[name])
    net = simulate(cfg, policy, rep=rep, check=True)         # raises InvariantError on violation
    _balances(net)
    if policy_name == "push" and name == "no_shortage":
        shortage = None          # push orders by its own s, S: CW shortage is possible even with ample start
    if policy_name == "pull" and name in ("default", "no_shortage"):
        shortage = None          # pull orders up to its own buffer: CW shortage is neither forced nor excluded
    n_short = 0
    for orders, stock, x in getattr(policy, "calls", []):                         # (3.6)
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
