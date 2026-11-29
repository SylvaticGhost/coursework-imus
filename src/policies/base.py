from abc import ABC

import numpy as np


def round_half_up(x: float) -> int:
    """Round to the nearest integer, halves up (s, S and order quantities are integers)."""
    return int(np.floor(x + 0.5))


def proportional_floor(orders: dict[int, int], stock: int) -> dict[int, int]:
    """Allocation (4.25): x_i = ⌊q_i · min(1, stock / Σq)⌋ (integer arithmetic, exact).

    Rounding down guarantees (4.14); the remainder (at most N − 1 units) stays at the CW.
    """
    total = sum(orders.values())
    if total <= stock:
        return dict(orders)
    return {i: q * stock // total for i, q in orders.items()}


class Policy(ABC):
    name: str
    def init_node(self, node, cfg) -> None: ...            # s, S or B0 at start
    def review_period(self, node) -> int: ...              # push: 7; pull: 1 (region) or 7 (CW)
    def control_update(self, node, k: int) -> None: ...    # T_forecast or T_DBM, phase 0.2
    def order_qty(self, node, k: int) -> int: ...          # q(M), phase 0.3
    def allocate(self, orders: dict[int, int], cs_on_hand: int,
                 regions) -> dict[int, int]: ...           # x(M), phase 0.4

    def snapshot(self, node) -> dict[str, float]:
        """Policy state worth tracing (opt-in `stats/recorder.py`); numbers only, never mutates."""
        return {}
