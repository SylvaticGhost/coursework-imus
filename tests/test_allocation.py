"""Allocation of CW stock under shortage (TEST_PLAN "test_allocation").

Rows 1–2: proportional rule (4.25) (push and the temporary order-mean policy).
Rows 3–5: allocation by buffer penetration (4.29) (pull) and the constraint (4.14) for both rules.
"""

from dataclasses import replace
from fractions import Fraction
from math import floor

import numpy as np
import pytest

from src.config import DEFAULT
from src.model.nodes import Warehouse
from src.policies.order_mean import OrderMean
from src.policies.pull import Pull
from src.policies.push import Push


def _push():
    cfg = replace(DEFAULT, push=replace(DEFAULT.push, a=0.2, b=0.05, g=0.1, k=1.0))
    return Push(cfg)


def _pull_with_regions(ips):
    """Pull policy and four regions whose inventory position is `ips` (all stock on hand)."""
    cfg = replace(DEFAULT, pull=replace(DEFAULT.pull, f=1.2))
    policy = Pull(cfg)
    regions = [Warehouse(i, ip) for i, ip in enumerate(ips)]
    for r in regions:
        policy.init_node(r, cfg)
    return policy, regions


POLICIES = {"push": _push, "order-mean": lambda: OrderMean(DEFAULT)}


# 1 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", POLICIES)
def test_proportional_rule_on_shortage(name):
    policy = POLICIES[name]()
    # hand cases: halving, and a rounding case with remainder
    assert policy.allocate({0: 12, 1: 20, 2: 30, 3: 40}, 51, None) == {0: 6, 1: 10, 2: 15, 3: 20}
    assert policy.allocate({0: 10, 1: 10, 2: 10}, 20, None) == {0: 6, 1: 6, 2: 6}      # remainder 2
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 5))
        q = {i: int(v) for i, v in enumerate(rng.integers(1, 5000, size=n))}
        stock = int(rng.integers(0, sum(q.values())))                                 # shortage
        x = policy.allocate(q, stock, None)
        ratio = min(Fraction(1), Fraction(stock, sum(q.values())))
        assert x == {i: floor(q[i] * ratio) for i in q}                               # (4.25), exact
        assert all(0 <= x[i] <= q[i] for i in q) and sum(x.values()) <= stock         # (4.14)
        assert stock - sum(x.values()) <= len(q) - 1                                  # remainder < N


# 2 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", POLICIES)
def test_no_shortage_fills_every_order(name):
    policy = POLICIES[name]()
    q = {0: 100, 2: 250, 3: 7}
    assert policy.allocate(q, 357, None) == q                  # stock = Σq exactly
    assert policy.allocate(q, 10_000, None) == q
    assert policy.allocate(q, 0, None) == {0: 0, 2: 0, 3: 0}   # empty CW: nothing ships


# 3 ------------------------------------------------------------------------------------------
def test_pull_serves_regions_in_descending_penetration():
    policy, regions = _pull_with_regions([1000, 300, 100, 400])
    B = [r.state["B"] for r in regions]
    pen = [Fraction(b - r.IP, b) for b, r in zip(B, regions)]
    assert sorted(range(4), key=lambda i: -pen[i]) == [2, 1, 0, 3]       # Tampa, Atlanta, S. Florida, Orlando
    orders = {i: B[i] - regions[i].IP for i in range(4)}                  # q = B − IP (4.28)
    x = policy.allocate(orders, 700, regions)
    assert x == {2: orders[2], 1: 700 - orders[2], 0: 0, 3: 0}            # Tampa in full, Atlanta the rest
    assert 0 < x[1] < orders[1]
    x = policy.allocate(orders, sum(orders.values()), regions)            # no shortage: everyone in full
    assert x == orders
    stock = orders[0] + orders[3] // 2
    x = policy.allocate({0: orders[0], 3: orders[3]}, stock, regions)     # only some regions ordered
    assert x == {0: orders[0], 3: stock - orders[0]}                      # S. Florida before Orlando
    assert 0 < x[3] < orders[3]


# 4 ------------------------------------------------------------------------------------------
def test_pull_ties_and_empty_cw():
    policy, regions = _pull_with_regions([0, 0, 0, 0])                    # penetration 1 everywhere
    orders = {i: regions[i].state["B"] for i in range(4)}
    stock = orders[0] + orders[1] // 2
    x = policy.allocate(orders, stock, regions)
    assert x == {0: orders[0], 1: orders[1] // 2, 2: 0, 3: 0}             # ties: lower region index first
    assert policy.allocate(orders, 0, regions) == {0: 0, 1: 0, 2: 0, 3: 0}


# 5 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["push", "order-mean", "pull"])
def test_allocation_satisfies_the_cw_constraint(name):
    rng = np.random.default_rng(5)
    for _ in range(300):
        n = int(rng.integers(1, 5))
        ids = sorted(int(i) for i in rng.choice(4, size=n, replace=False))
        q = {i: int(rng.integers(1, 5000)) for i in ids}
        stock = int(rng.integers(0, 2 * sum(q.values())))
        if name == "pull":
            policy, regions = _pull_with_regions([int(v) for v in rng.integers(0, 1500, size=4)])
        else:
            policy, regions = POLICIES[name](), None
        x = policy.allocate(q, stock, regions)
        assert set(x) == set(q)
        assert all(isinstance(v, int) and 0 <= v <= q[i] for i, v in x.items())      # (4.14)
        assert sum(x.values()) <= stock
        if sum(q.values()) <= stock:
            assert x == q
        elif name == "pull":
            assert sum(x.values()) == stock                                          # (4.29) ships everything
