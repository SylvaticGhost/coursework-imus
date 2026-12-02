"""Factor levels of the 2³ design (chapter 6) → modified copies of the configuration.

X1 is the policy and needs no change of the configuration. X2 scales the spread of the sea transit
around its mean, L' = μ + c·(L − μ): for the triangular law this is again triangular with the
end points and the mode moved towards (c < 1) or away from (c > 1) the mean, so E[L_sea] and E[L_c]
are unchanged and σ[L_sea] is multiplied by c. X3 sets the seasonality amplitude κ (3.2).
Levels are coded −1 / +1 and read from `DoeParams`.
"""

from __future__ import annotations

from dataclasses import replace

from .config import Config, Tri

LEVELS = (-1, 1)


def spread_tri(tri: Tri, c: float) -> Tri:
    """Tri(μ + c(a − μ), μ + c(m − μ), μ + c(b − μ)): the same mean, standard deviation × c."""
    if c <= 0:
        raise ValueError("spread_tri: requires c > 0")
    mu = tri.mean
    return Tri(mu + c * (tri.a - mu), mu + c * (tri.m - mu), mu + c * (tri.b - mu))


def _level(pair: tuple[float, float], x: int) -> float:
    if x not in LEVELS:
        raise ValueError(f"coded level must be -1 or +1, got {x}")
    return pair[0] if x < 0 else pair[1]


def factor_values(cfg: Config, x2: int, x3: int) -> tuple[float, float]:
    """Natural values (c, κ) of the coded levels x2, x3."""
    return _level(cfg.doe.sea_spread, x2), _level(cfg.doe.kappa, x3)


def scenario(cfg: Config, x2: int, x3: int) -> Config:
    """Copy of `cfg` with X2 (sea transit spread) and X3 (κ) at the coded levels x2, x3.

    The spread is applied to the transit of `cfg` itself, so the base `sea_tri` of Table 3.1 is the
    centre (c = 1) of the design.
    """
    c, kappa = factor_values(cfg, x2, x3)
    leadtime = replace(cfg.leadtime, sea_tri=spread_tri(cfg.leadtime.sea_tri, c))
    demand = replace(cfg.demand, kappa=kappa)
    return replace(cfg, leadtime=leadtime, demand=demand)
