"""Allocation of CW stock under shortage (TEST_PLAN "test_allocation").

Push rows (proportional rule (4.25)). The pull rows (4.31) are added with `policies/pull.py`.
"""

from fractions import Fraction
from math import floor

import numpy as np
import pytest

from src.config import DEFAULT
from src.policies.push import Push
from src.policies.order_mean import OrderMean


def _push():
    from dataclasses import replace
    cfg = replace(DEFAULT, push=replace(DEFAULT.push, a=0.2, b=0.05, g=0.1, k=1.0))
    return Push(cfg)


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
