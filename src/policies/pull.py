"""Pull policy: TOC buffers replenished by consumption, report section 3.5 ((3.11)–(3.13)).

Every node keeps a static buffer B = ⌈f·d_max·T_rep⌉ (section 3.5) in `node.state["B"]`. Dynamic Buffer
Management is not modelled (report section 2.6): mean demand has no trend, so DBM has nothing to adapt
to, and in the earlier version it drove every buffer to the floor ⌈d_max·T_rep⌉ whatever f was. No
forecast and no random numbers are used. Regions order every day, the CW every R_c days, both up to the
buffer (3.12). The CW stock is shared in the order of buffer penetration (3.13).

Rules fixed in report section 3.5:
  * d_max (3.11) for a fractional T_rep: the last day of the window enters with the weight
    T_rep − ⌊T_rep⌋ (a true average over T_rep days); the year is periodic, windows may wrap;
  * f > 0 may be below 1: d_max is the peak-window demand, so B at f < 1 still exceeds the mean demand
    over T_rep;
  * ties in (3.13) are broken by region index.
"""

from __future__ import annotations

from fractions import Fraction
from math import ceil, floor

import numpy as np

from ..config import Config
from ..inputs.calendar import DAYS_IN_YEAR, mu_path
from .base import Policy
_ROUND_DIGITS = 9        # guards ceil() against float noise on products that are integers in exact arithmetic


def d_max(mu_daily, T_rep: float) -> float:
    """Largest mean daily demand over a window of T_rep days (3.11).

    `mu_daily` holds μ(k) for one year (days 0 … 364); the year repeats, so windows may wrap around
    its end. A fractional part of T_rep weights the last day of the window.
    """
    mu = np.asarray(mu_daily, dtype=float)
    n, frac = int(floor(T_rep)), T_rep - floor(T_rep)
    length = len(mu)
    ext = np.tile(mu, 2 + (n + 1) // length)               # enough periods for the longest window
    cum = np.concatenate(([0.0], np.cumsum(ext)))
    t = np.arange(length)
    sums = cum[t + n] - cum[t] + frac * ext[t + n]
    return float(sums.max() / T_rep)


def buffer_size(mu_daily, T_rep: float, f: float) -> int:
    """B = ⌈f·d_max·T_rep⌉, formula (section 3.5) with T_rep from section 3.5 and d_max from (3.11)."""
    return ceil(round(f * d_max(mu_daily, T_rep) * T_rep, _ROUND_DIGITS))


class Pull(Policy):
    name = "pull"

    def __init__(self, cfg: Config) -> None:
        if cfg.pull.f is None:
            raise ValueError("pull parameters not set: f")
        self.cfg = cfg
        d = cfg.demand
        self._mu = mu_path(d.mu, d.s_m, d.kappa, DAYS_IN_YEAR)          # (N, 365), μ_i(k) of (3.2)

    # -- Policy interface -------------------------------------------------------------------
    def init_node(self, node, cfg: Config) -> None:
        """Static buffer (section 3.5) with T_rep from section 3.5 and d_max from (3.11)."""
        if node.is_central:
            mu, T_rep = self._mu.sum(axis=0), cfg.T_rep_cw
        else:
            mu, T_rep = self._mu[node.index], cfg.T_rep_region(node.index)
        node.state = {"B": buffer_size(mu, T_rep, cfg.pull.f)}

    def review_period(self, node) -> int:
        return self.cfg.R_c if node.is_central else 1

    def control_update(self, node, k: int) -> None:
        """No control update: the buffer is static (DBM is not modelled, section 2.6)."""

    def snapshot(self, node) -> dict[str, float]:
        """Buffer size (constant during a run)."""
        return {"B": node.state["B"]}

    def order_qty(self, node, k: int) -> int:
        """(3.12): q = max(0, B − IP)."""
        return max(0, node.state["B"] - node.IP)

    def allocate(self, orders: dict[int, int], cs_on_hand: int, regions) -> dict[int, int]:
        """(3.13): regions in descending penetration (B − IP)/B, each filled to its order in turn."""
        def penetration(i: int) -> Fraction:
            B = regions[i].state["B"]
            return Fraction(B - regions[i].IP, B)

        remaining = cs_on_hand
        x = {}
        for i in sorted(orders, key=lambda i: (-penetration(i), i)):
            x[i] = min(orders[i], remaining)
            remaining -= x[i]
        return x
