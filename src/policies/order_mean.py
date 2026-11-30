"""Temporary "order the mean" policy for building and verifying the model (implementation step 2).

Open loop, no forecast and no feedback: every region orders its mean demand each day, the CW orders
the mean network demand of one review period every R_c days. `scale` < 1 gives a chronic shortage
(lost sales, CW running dry), `scale` > 1 a surplus. Mean demand comes from the configuration
(`calendar.mu_path`), never from the sampled `InputPaths`. Not one of the policies compared in the
coursework; kept as a test fixture.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..inputs.calendar import mu_path
from .base import Policy, proportional_floor, round_half_up as _round_half_up


class OrderMean(Policy):
    name = "order-mean"

    def __init__(self, cfg: Config, scale: float = 1.0) -> None:
        if scale < 0:
            raise ValueError("scale must be non-negative")
        self.scale = scale
        self.R_c = cfg.R_c
        d = cfg.demand
        self._mu = mu_path(d.mu, d.s_m, d.kappa, cfg.horizon.T)               # (N, T)
        self._cum = np.concatenate(([0.0], np.cumsum(self._mu.sum(axis=0))))  # network demand

    def init_node(self, node, cfg) -> None:
        pass

    def review_period(self, node) -> int:
        return self.R_c if node.is_central else 1

    def control_update(self, node, k: int) -> None:
        pass

    def order_qty(self, node, k: int) -> int:
        if node.is_central:
            T = self._mu.shape[1]
            return _round_half_up(self.scale * (self._cum[min(k + self.R_c, T)] - self._cum[k]))
        return _round_half_up(self.scale * self._mu[node.index, k])

    def allocate(self, orders: dict[int, int], cs_on_hand: int, regions) -> dict[int, int]:
        """Proportional to the orders with rounding down (the same rule as (4.23))."""
        return proportional_floor(orders, cs_on_hand)
