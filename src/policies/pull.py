"""Pull policy: TOC buffers replenished by consumption, report section 4.5 ((4.26)–(4.29)).

Every node keeps a static buffer B = ⌈f·d_max·T_rep⌉ (2.3) in `node.state["B"]`. Dynamic Buffer
Management is not modelled (report section 3.7): mean demand has no trend, so DBM has nothing to adapt
to, and in the earlier version it drove every buffer to the floor ⌈d_max·T_rep⌉ whatever f was. No
forecast and no random numbers are used. Regions order every day, the CW every R_c days, both up to the
buffer (4.28). The CW stock is shared in the order of buffer penetration (4.29).

Rules fixed in report section 4.5:
  * T_rep (4.26) is rounded up to whole days, so the d_max window (4.27) holds whole days; the year
    is periodic, windows may wrap;
  * f > 0 may be below 1: d_max is the peak-window demand, so B at f < 1 still exceeds the mean demand
    over T_rep;
  * ties in (4.29) are broken by region index.
"""

from __future__ import annotations

from fractions import Fraction
from math import ceil

import numpy as np

from ..config import Config
from ..inputs.calendar import DAYS_IN_YEAR, mu_path
from .base import Policy
_ROUND_DIGITS = 9        # guards ceil() against float noise on products that are integers in exact arithmetic


def d_max(mu_daily, T_rep: int) -> float:
    """Largest mean daily demand over a window of T_rep whole days (4.27).

    `mu_daily` holds μ(k) for one year (days 0 … 364); the year repeats, so windows may wrap around
    its end. T_rep is an integer number of days (4.26).
    """
    if int(T_rep) != T_rep or T_rep < 1:
        raise ValueError(f"T_rep: a positive whole number of days, got {T_rep}")
    n = int(T_rep)
    mu = np.asarray(mu_daily, dtype=float)
    length = len(mu)
    ext = np.tile(mu, 2 + n // length)                     # enough periods for the longest window
    cum = np.concatenate(([0.0], np.cumsum(ext)))
    t = np.arange(length)
    return float((cum[t + n] - cum[t]).max() / n)


def buffer_size(mu_daily, T_rep: int, f: float) -> int:
    """B = ⌈f·d_max·T_rep⌉, formula (2.3) with T_rep from (4.26) and d_max from (4.27)."""
    return ceil(round(f * d_max(mu_daily, T_rep) * T_rep, _ROUND_DIGITS))


class Pull(Policy):
    name = "pull"

    def __init__(self, cfg: Config) -> None:
        if cfg.pull.f is None:
            raise ValueError("pull parameters not set: f")
        self.cfg = cfg
        d = cfg.demand
        self._mu = mu_path(d.mu, d.s_m, d.kappa, DAYS_IN_YEAR)          # (N, 365), μ_i(k) of (4.2)

    # -- Policy interface -------------------------------------------------------------------
    def init_node(self, node, cfg: Config) -> None:
        """Static buffer (2.3) with T_rep from (4.26) and d_max from (4.27)."""
        if node.is_central:
            mu, T_rep = self._mu.sum(axis=0), cfg.T_rep_cw
        else:
            mu, T_rep = self._mu[node.index], cfg.T_rep_region(node.index)
        node.state = {"B": buffer_size(mu, T_rep, cfg.pull.f)}

    def review_period(self, node) -> int:
        return self.cfg.R_c if node.is_central else 1

    def control_update(self, node, k: int) -> None:
        """No control update: the buffer is static (DBM is not modelled, section 3.7)."""

    def snapshot(self, node) -> dict[str, float]:
        """Buffer size (constant during a run)."""
        return {"B": node.state["B"]}

    def order_qty(self, node, k: int) -> int:
        """(4.28): q = max(0, B − IP)."""
        return max(0, node.state["B"] - node.IP)

    def allocate(self, orders: dict[int, int], cs_on_hand: int, regions) -> dict[int, int]:
        """(4.29): regions in descending penetration (B − IP)/B, each filled to its order in turn."""
        def penetration(i: int) -> Fraction:
            B = regions[i].state["B"]
            return Fraction(B - regions[i].IP, B)

        remaining = cs_on_hand
        x = {}
        for i in sorted(orders, key=lambda i: (-penetration(i), i)):
            x[i] = min(orders[i], remaining)
            remaining -= x[i]
        return x
