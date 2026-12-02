"""Opt-in daily trace of a run (`daily_state`): end-of-day snapshots for every day 0 … T−1.

Off in mass runs (`Network.recorder` is `None`); used by the Welch procedure (section 4.5), the
trajectory figures and `python -m src run --trace`. It reads the nodes only and never changes the
model: a run with and without a recorder gives identical results. Nothing is printed and nothing is
written until `to_csv` is called.

Policy-specific values (e.g. the pull buffer B) come through `Policy.snapshot(node)`, so this module
holds no policy logic.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


class Recorder:
    def __init__(self, T: int, N: int) -> None:
        self.T, self.N = T, N
        self.on_hand_cw = np.zeros(T, dtype=np.int64)
        self.in_transit_cw = np.zeros(T, dtype=np.int64)
        self.on_hand = np.zeros((N, T), dtype=np.int64)        # M_k(P_stock,i)
        self.in_transit = np.zeros((N, T), dtype=np.int64)     # M_τ,k(T_ship,i)
        self.sales = np.zeros((N, T), dtype=np.int64)          # daily sales of region i
        self.lost = np.zeros((N, T), dtype=np.int64)           # daily lost demand of region i
        self.cw_orders = np.zeros(T, dtype=np.int64)           # 1 if the CW ordered on day d
        self.extra: dict[str, np.ndarray] = {}                 # policy snapshots: "<key>_cw", "<key>_r<i>"
        self._sales0 = [0] * N
        self._lost0 = [0] * N
        self._orders0 = 0

    def record(self, net, d: int) -> None:
        """Snapshot of day d (RECORD phase, after all firings of the day)."""
        cw = net.cw
        self.on_hand_cw[d] = cw.on_hand
        self.in_transit_cw[d] = cw.in_transit
        self.cw_orders[d] = cw.n_orders - self._orders0
        self._orders0 = cw.n_orders
        for r in net.regions:
            i = r.index
            self.on_hand[i, d] = r.on_hand
            self.in_transit[i, d] = r.in_transit
            self.sales[i, d] = r.sales - self._sales0[i]
            self.lost[i, d] = r.lost - self._lost0[i]
            self._sales0[i], self._lost0[i] = r.sales, r.lost
        for label, node in (("cw", cw), *((f"r{r.index}", r) for r in net.regions)):
            for key, value in net.policy.snapshot(node).items():
                series = self.extra.setdefault(f"{key}_{label}", np.full(self.T, np.nan))
                series[d] = value

    # -- derived series ---------------------------------------------------------------------
    @property
    def on_hand_network(self) -> np.ndarray:
        """Σ M_k(P_stock) of the CW and all regions, the integrand of Ī (3.15)."""
        return self.on_hand_cw + self.on_hand.sum(axis=0)

    @property
    def in_transit_network(self) -> np.ndarray:
        """In-transit stock of the network, the integrand of Ī_tr (section 3.6)."""
        return self.in_transit_cw + self.in_transit.sum(axis=0)

    def columns(self) -> dict[str, np.ndarray]:
        cols: dict[str, np.ndarray] = {"on_hand_cw": self.on_hand_cw, "in_transit_cw": self.in_transit_cw,
                                       "cw_orders": self.cw_orders}
        for i in range(self.N):
            cols[f"on_hand_r{i}"] = self.on_hand[i]
            cols[f"in_transit_r{i}"] = self.in_transit[i]
            cols[f"sales_r{i}"] = self.sales[i]
            cols[f"lost_r{i}"] = self.lost[i]
        cols.update(self.extra)
        return cols

    def to_csv(self, path: Path) -> None:
        """Write `daily_state`: one row per day (0-based), one column per series."""
        cols = self.columns()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["day", *cols])
            for d in range(self.T):
                w.writerow([d, *(_cell(c[d]) for c in cols.values())])


def _cell(x) -> str:
    return "" if isinstance(x, float) and x != x else str(x.item() if hasattr(x, "item") else x)
