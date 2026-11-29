"""Push policy: (R, s, S) with Holt–Winters forecast, report section 4.4 ((4.22)–(4.25)).

Every node (the CW and each region) keeps a `HoltWinters` forecaster in `node.state`:
  * a region forecasts its weekly sales (the increment of P_sold over the week);
  * the CW forecasts the weekly sum of the regional *orders* q_i (requested, not shipped).
The forecast and the levels s, S are updated once a week in the CONTROL phase (Table 3.2, event 7),
after that day's sales and before the reviews of the same day (Table 4.3 priorities), so the observed
week is days d−6 … d. Reviews (events 4, 6) use the stored s, S. No random numbers are used.
"""

from __future__ import annotations

from math import sqrt

from ..config import Config
from ..forecast.holt_winters import HoltWinters
from ..inputs.calendar import DAYS_IN_WEEK
from ..inputs.leadtime import Lc_moments
from .base import Policy, proportional_floor, round_half_up


def reorder_levels(hw: HoltWinters, L_mean: float, L_sd: float, R: float, k: float) -> tuple[int, int]:
    """Integer reorder point s and order-up-to level S (4.22)–(4.23).

    s = D̂(L̄ + R) + k·σ_(L+R),  S = s + D̂(R),
    σ_(L+R) = √((L̄ + R)·σ_d² + d̂²·σ_L²),  σ_d = σ_w / √7,  d̂ = D̂(L̄ + R) / (L̄ + R).
    The exact s and S are rounded separately ("значення s і S округлюються до цілого").
    """
    horizon = L_mean + R
    D_risk = hw.demand(horizon)
    d_hat = D_risk / horizon
    sigma_d = hw.sigma_w / sqrt(DAYS_IN_WEEK)
    sigma = sqrt(horizon * sigma_d ** 2 + d_hat ** 2 * L_sd ** 2)
    s = D_risk + k * sigma
    S = s + hw.demand(R)
    return round_half_up(s), round_half_up(S)


class Push(Policy):
    name = "push"

    def __init__(self, cfg: Config) -> None:
        p = cfg.push
        missing = [n for n in ("a", "b", "g", "k") if getattr(p, n) is None]
        if missing:
            raise ValueError(f"push parameters not set: {', '.join(missing)}")
        self.cfg = cfg
        self._week_orders = 0          # Σ q_i placed by the regions since the last weekly update (CW input)

    # -- Policy interface -------------------------------------------------------------------
    def init_node(self, node, cfg: Config) -> None:
        """Initial forecast from the historical means, hence initial s and S (Table 4.2)."""
        if node.is_central:
            mu = sum(cfg.demand.mu)
            L_mean, L_sd = Lc_moments(cfg.leadtime)
            R = cfg.push.R_c
        else:
            mu = cfg.demand.mu[node.index]
            L_mean, L_sd = cfg.delivery.mean(node.index), cfg.delivery.sd(node.index)
            R = cfg.push.R_r
        node.state = {"hw": HoltWinters.from_config(cfg, mu), "L_mean": L_mean, "L_sd": L_sd,
                      "R": R, "sales_mark": 0}
        self._set_levels(node)

    def review_period(self, node) -> int:
        return self.cfg.push.R_c if node.is_central else self.cfg.push.R_r

    def control_update(self, node, k: int) -> None:
        """Weekly forecast and level update (event 7); day k = 0 only sets the baseline."""
        if k % DAYS_IN_WEEK != 0:
            return
        st = node.state
        if k > 0:
            if node.is_central:
                y, self._week_orders = self._week_orders, 0
            else:
                y = node.sales - st["sales_mark"]
            st["hw"].update(y)
            self._set_levels(node)
        elif node.is_central:
            self._week_orders = 0
        if not node.is_central:
            st["sales_mark"] = node.sales

    def order_qty(self, node, k: int) -> int:
        """(4.24): q = S − IP if IP < s, otherwise 0."""
        s, S = node.state["s"], node.state["S"]
        q = S - node.IP if node.IP < s else 0
        if not node.is_central:
            self._week_orders += q
        return q

    def allocate(self, orders: dict[int, int], cs_on_hand: int, regions) -> dict[int, int]:
        """Proportional to the orders, rounded down (4.25)."""
        return proportional_floor(orders, cs_on_hand)

    # -- internals --------------------------------------------------------------------------
    def _set_levels(self, node) -> None:
        st = node.state
        st["s"], st["S"] = reorder_levels(st["hw"], st["L_mean"], st["L_sd"], st["R"], self.cfg.push.k)
