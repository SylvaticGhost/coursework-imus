"""Statistics accumulators (section 4.6): end-of-day snapshots over the observation interval.

K = {T_w + 1, …, T} in the report's 1-based days is d = T_w … T−1 here. "Reset at T_w" is done
by storing a baseline of the lifetime counters at the end of day T_w − 1 and summing the stocks
only for d ≥ T_w, so the lifetime counters used by the invariants stay intact.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Config
from ..model.nodes import CentralWarehouse, Warehouse


@dataclass(frozen=True)
class Baseline:
    sales: tuple[int, ...]
    lost: tuple[int, ...]
    cw_orders: int
    region_dispatches: tuple[int, ...]


class Collector:
    def __init__(self, cfg: Config, cw: CentralWarehouse, regions: list[Warehouse]) -> None:
        self.T_w = cfg.horizon.T_w
        self.cw = cw
        self.regions = regions
        self.baseline: Baseline | None = None
        self.days = 0                                   # |K|
        self.sum_cw = 0                                 # Σ_k M_k(P_stock,CW)
        self.sum_region = [0] * len(regions)            # Σ_k M_k(P_stock,i)
        self.sum_transit = 0                            # Σ_k (M_τ,k(T_supply) + Σ_i M_τ,k(T_ship,i))

    def record(self, d: int) -> None:
        """End-of-day snapshot of day d (RECORD phase)."""
        if d == self.T_w - 1:
            self.baseline = Baseline(
                sales=tuple(r.sales for r in self.regions),
                lost=tuple(r.lost for r in self.regions),
                cw_orders=self.cw.n_orders,
                region_dispatches=tuple(r.n_dispatches for r in self.regions),
            )
        elif d >= self.T_w:
            self.days += 1
            self.sum_cw += self.cw.on_hand
            for i, r in enumerate(self.regions):
                self.sum_region[i] += r.on_hand
            self.sum_transit += self.cw.in_transit + sum(r.in_transit for r in self.regions)
