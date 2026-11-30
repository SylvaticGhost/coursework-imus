"""Pull policy: TOC buffers with Dynamic Buffer Management, report section 4.5 ((4.26)–(4.31)).

Every node keeps a `BufferManager` (`policies/dbm.py`) in `node.state["dbm"]`. No forecast and no
random numbers are used. Regions order every day, the CW every R_c days, both up to the buffer (4.28).
The CW stock is shared in the order of buffer penetration (4.31).

Rules fixed in report section 4.5 ((4.27)–(4.31) and the text after them):
  * the zone (4.29) compares the stock on hand M(P_stock) with the buffer; for the CW with the buffer
    in hand B_CW − A_CW(k), where A_CW(k) is the expected pipeline (`cw_allowance`): about 90 % of
    B_CW is in transit, so against the whole buffer the CW would always be red and "too much red"
    would ratchet B_CW up (report section 5.7). The allocation (4.31) ranks by (B − IP)/B;
  * d_max (4.27) for a fractional T_rep: the last day of the window enters with the weight
    T_rep − ⌊T_rep⌋ (a true average over T_rep days); the year is periodic, windows may wrap;
  * B_0 = ⌈f·d_max·T_rep⌉ (2.3), B_min = ⌈d_max·T_rep⌉ (without f);
  * ties in (4.31) are broken by region index.
"""

from __future__ import annotations

from fractions import Fraction
from math import ceil, floor

import numpy as np

from ..config import Config
from ..inputs.calendar import DAYS_IN_YEAR, mu_path
from .base import Policy
from .dbm import BufferManager, Zone

_ZONE_CODE = {Zone.GREEN: 0, Zone.YELLOW: 1, Zone.RED: 2}

_ROUND_DIGITS = 9        # guards ceil() against float noise on products that are integers in exact arithmetic


def d_max(mu_daily, T_rep: float) -> float:
    """Largest mean daily demand over a window of T_rep days (4.27).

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


def cw_allowance(mu_network, L_mean: float) -> np.ndarray:
    """Expected CW pipeline A_CW(k) = ⌈d̂(k)·L̄_c⌉ for every day of the year (section 4.5, after (4.29)).

    d̂(k) is the mean network demand μ(j) over the last n = round(L̄_c) days j = k − n + 1 … k
    (the year is periodic), i.e. the consumption the goods now in transit were ordered for.
    """
    mu = np.asarray(mu_network, dtype=float)
    n = int(round(L_mean))
    length = len(mu)
    ext = np.tile(mu, 2 + n // length)
    cum = np.concatenate(([0.0], np.cumsum(ext)))
    end = np.arange(length) + length * (1 + n // length) + 1   # one period ahead so k − n + 1 ≥ 0
    d_hat = (cum[end] - cum[end - n]) / n
    return np.ceil(np.round(d_hat * L_mean, _ROUND_DIGITS)).astype(np.int64)


def buffer_sizes(cfg: Config, mu_daily, T_rep: float, f: float) -> tuple[int, int]:
    """(B_0, B_min) = (⌈f·d_max·T_rep⌉, ⌈d_max·T_rep⌉), formulas (2.3) and (4.30)."""
    base = d_max(mu_daily, T_rep) * T_rep
    return (ceil(round(f * base, _ROUND_DIGITS)), ceil(round(base, _ROUND_DIGITS)))


class Pull(Policy):
    name = "pull"

    def __init__(self, cfg: Config) -> None:
        if cfg.pull.f is None:
            raise ValueError("pull parameters not set: f")
        self.cfg = cfg
        d = cfg.demand
        self._mu = mu_path(d.mu, d.s_m, d.kappa, DAYS_IN_YEAR)          # (N, 365), μ_i(k) of (4.2)
        self._allowance_cw = cw_allowance(self._mu.sum(axis=0), cfg.leadtime.mean_L_c)

    # -- Policy interface -------------------------------------------------------------------
    def init_node(self, node, cfg: Config) -> None:
        """Initial buffer (2.3) with T_rep from (4.26) and d_max from (4.27); window W from (4.30)."""
        if node.is_central:
            mu, T_rep, W = self._mu.sum(axis=0), cfg.T_rep_cw, cfg.W_cw
        else:
            mu, T_rep, W = self._mu[node.index], cfg.T_rep_region(node.index), cfg.W_region(node.index)
        B0, B_min = buffer_sizes(cfg, mu, T_rep, cfg.pull.f)
        node.state = {"dbm": BufferManager(B0, B_min, W, cfg.pull)}

    def review_period(self, node) -> int:
        return self.cfg.R_c if node.is_central else 1

    def control_update(self, node, k: int) -> None:
        """T_DBM: daily zone check and buffer adjustment (4.29)–(4.30), for the CW as well."""
        allowance = int(self._allowance_cw[k % DAYS_IN_YEAR]) if node.is_central else 0
        node.state["allowance"] = allowance
        node.state["dbm"].update(node.on_hand, allowance)

    def snapshot(self, node) -> dict[str, float]:
        """Buffer size and the zone of today's on-hand stock (0 green, 1 yellow, 2 red) for the DBM figure."""
        dbm = node.state["dbm"]
        return {"B": dbm.B, "zone": _ZONE_CODE[dbm.zone(node.on_hand, node.state.get("allowance", 0))]}

    def order_qty(self, node, k: int) -> int:
        """(4.28): q = max(0, B − IP)."""
        return max(0, node.state["dbm"].B - node.IP)

    def allocate(self, orders: dict[int, int], cs_on_hand: int, regions) -> dict[int, int]:
        """(4.31): regions in descending penetration (B − IP)/B, each filled to its order in turn."""
        def penetration(i: int) -> Fraction:
            B = regions[i].state["dbm"].B
            return Fraction(B - regions[i].IP, B)

        remaining = cs_on_hand
        x = {}
        for i in sorted(orders, key=lambda i: (-penetration(i), i)):
            x[i] = min(orders[i], remaining)
            remaining -= x[i]
        return x
