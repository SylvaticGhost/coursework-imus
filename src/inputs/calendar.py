"""Model calendar and seasonal mean demand μ_i(k) (4.2)–(4.3).

Year of 365 days without leap years; day k = 0 is 1 January. Months are 0-based (0 = January).

Note for the report: the 12 indices s_m average to 1.00 over months, but the day-weighted mean is
≈ 1.0014 (February is short and has a low index), so annual demand is ≈ 0.14 % above 365·μ_i
at κ = 1. The indices are intentionally not renormalized.
"""

from __future__ import annotations

import numpy as np

DAYS_IN_MONTH: tuple[int, ...] = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
DAYS_IN_YEAR: int = sum(DAYS_IN_MONTH)
MONTHS_IN_YEAR: int = len(DAYS_IN_MONTH)
DAYS_IN_WEEK: int = 7

_MONTH_OF_DAY_OF_YEAR = np.repeat(np.arange(MONTHS_IN_YEAR), DAYS_IN_MONTH)


def month_of_day(k) -> np.ndarray:
    """Month (0..11) of model day k (scalar or array)."""
    return _MONTH_OF_DAY_OF_YEAR[np.asarray(k) % DAYS_IN_YEAR]


def scaled_indices(s_m, kappa: float) -> np.ndarray:
    """s_m(κ) = 1 + κ·(s_m − 1) (4.3). Raises ValueError if any index is not positive."""
    s = 1.0 + kappa * (np.asarray(s_m, dtype=float) - 1.0)
    if np.any(s <= 0):
        raise ValueError(f"kappa={kappa}: scaled seasonality indices must be positive")
    return s


def mu_path(mu, s_m, kappa: float, T: int) -> np.ndarray:
    """μ_i(k) = μ_i · s_m(k) (4.2) for days k = 0..T−1; shape (N, T)."""
    s = scaled_indices(s_m, kappa)[month_of_day(np.arange(T))]
    return np.asarray(mu, dtype=float)[:, None] * s[None, :]
