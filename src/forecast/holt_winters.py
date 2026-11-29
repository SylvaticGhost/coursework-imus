"""Multiplicative Holt–Winters forecast of weekly volumes and the smoothed MAD (4.17)–(4.21).

The forecaster is a plain state machine: it knows nothing about the network or the policy. The
caller (the push policy, step 3) aggregates the observed weekly volume y_t (regional sales, or
the sum of regional orders for the CW) and calls `update(y)` once per week.

Indexing. Weeks are numbered w = 0, 1, 2, … (week w covers model days 7w+1 … 7w+7: the weekly
update on day 7(w+1) runs after that day's sales, see `policies/push.py`). The report's
level and trend ℓ_0, u_0 are the state before the first observation. The m seasonal coefficients
are kept in a ring: slot w mod m holds c_(w−m) until week w is observed, then c_w. The one-step
forecast ŷ_t of (4.21) is the forecast made before y_t is seen, i.e. `forecast(1)` just before
`update`, which is what `update` returns.

ASSUMPTIONS (the report is silent; see README, open questions):
  * the initial MAD is `mad` (default 0) — the report gives ℓ_0, u_0, c but no MAD_0;
  * a week belongs to the month of its middle day, 7w+4 (the majority of its 7 days);
  * the initial seasonal coefficients are the κ-scaled indices s_m(κ) of (4.3), not the raw s_m
    of Table 1.1; they coincide at κ = 1 and keep the forecast unbiased at other κ.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..inputs.calendar import DAYS_IN_WEEK, month_of_day, scaled_indices


class ForecastError(ArithmeticError):
    """The recursion left its domain (non-positive level makes (4.19) undefined)."""


class HoltWinters:
    """State of the multiplicative Holt–Winters method (4.17)–(4.20) with the MAD of (4.21)."""

    def __init__(self, level: float, season, a: float, b: float, g: float, omega: float,
                 sigma_per_mad: float = 1.25, trend: float = 0.0, mad: float = 0.0) -> None:
        season = np.array(season, dtype=float)               # copy: the ring is mutated
        if season.ndim != 1 or len(season) < 2:
            raise ValueError("season: expected a 1-D array of at least m = 2 coefficients")
        if np.any(season <= 0):
            raise ValueError("season: seasonal coefficients must be positive")
        for name, v in (("a", a), ("b", b), ("g", g), ("omega", omega)):
            if not 0.0 < v < 1.0:
                raise ValueError(f"{name}: requires 0 < {name} < 1")
        if level <= 0:
            raise ValueError("level: ℓ_0 must be positive")
        if mad < 0 or sigma_per_mad <= 0:
            raise ValueError("mad must be >= 0 and sigma_per_mad > 0")
        self.m = len(season)
        self.a, self.b, self.g, self.omega = a, b, g, omega
        self.sigma_per_mad = sigma_per_mad
        self.level = float(level)
        self.trend = float(trend)
        self.mad = float(mad)
        self.n = 0                                           # weeks observed so far
        self._season = season

    @classmethod
    def from_config(cls, cfg: Config, mu: float) -> "HoltWinters":
        """Report start (section 4.4): ℓ_0 = 7·μ, u_0 = 0, c = indices of the week's month.

        `mu` is μ_i of a region, or Σ μ_i for the CW. a, b, g must be set in `cfg.push`.
        """
        p = cfg.push
        missing = [n for n in ("a", "b", "g") if getattr(p, n) is None]
        if missing:
            raise ValueError(f"push parameters not set: {', '.join(missing)}")
        return cls(level=DAYS_IN_WEEK * mu, season=initial_season(cfg), a=p.a, b=p.b, g=p.g,
                   omega=p.omega, sigma_per_mad=p.sigma_per_mad)

    # -- forecast ---------------------------------------------------------------------------
    def forecast(self, h: int = 1) -> float:
        """ŷ_(t+h) = (ℓ_t + h·u_t)·c_(t+h−m), h = 1..m (4.20); t is the last observed week."""
        if not 1 <= h <= self.m:
            raise ValueError(f"h: requires 1 <= h <= m = {self.m}, got {h}")
        return (self.level + h * self.trend) * self._season[(self.n - 1 + h) % self.m]

    def demand(self, days: float) -> float:
        """D̂(H) of (4.22): the sum of weekly forecasts over the next H days.

        Whole weeks are summed; the last, partial week is taken proportionally.
        """
        if not 0 <= days <= DAYS_IN_WEEK * self.m:
            raise ValueError(f"days: requires 0 <= H <= 7m = {DAYS_IN_WEEK * self.m}, got {days}")
        full = int(days // DAYS_IN_WEEK)
        part = (days - DAYS_IN_WEEK * full) / DAYS_IN_WEEK
        total = sum(self.forecast(h) for h in range(1, full + 1))
        if part > 0:
            total += part * self.forecast(full + 1)
        return total

    @property
    def sigma_w(self) -> float:
        """σ_w,t = 1.25·MAD_t (4.21): sd of the weekly forecast error."""
        return self.sigma_per_mad * self.mad

    # -- observation ------------------------------------------------------------------------
    def update(self, y: float) -> float:
        """Observe the volume y_t of the week just ended: (4.17)–(4.19) and MAD (4.21).

        Returns the one-step forecast ŷ_t that was made before y_t was seen.
        """
        if y < 0:
            raise ValueError(f"y: weekly volume must be non-negative, got {y}")
        i = self.n % self.m
        c_old = self._season[i]                                       # c_(t−m)
        base = self.level + self.trend                                # ℓ_(t−1) + u_(t−1)
        y_hat = base * c_old                                          # ŷ_t, h = 1 (4.20)
        level = self.a * y / c_old + (1 - self.a) * base              # (4.17)
        if level <= 0:
            raise ForecastError(f"level {level:.4g} <= 0 after week {self.n}: (4.19) undefined")
        trend = self.b * (level - self.level) + (1 - self.b) * self.trend      # (4.18)
        self._season[i] = self.g * y / level + (1 - self.g) * c_old            # (4.19)
        self.mad = self.omega * abs(y - y_hat) + (1 - self.omega) * self.mad  # (4.21)
        self.level, self.trend = level, trend
        self.n += 1
        return y_hat


def initial_season(cfg: Config) -> np.ndarray:
    """Initial seasonal coefficients c for weeks 0..m−1 (section 4.4).

    Week w is the one observed by the (w+1)-th weekly update, i.e. days 7w + 1 … 7w + 7 (the
    update runs after the day's sales). It gets the κ-scaled index (4.3) of the month containing
    its middle day 7w + 4.
    """
    weeks = np.arange(cfg.push.m)
    middle = DAYS_IN_WEEK * weeks + DAYS_IN_WEEK // 2 + 1
    return scaled_indices(cfg.demand.s_m, cfg.demand.kappa)[month_of_day(middle)]
