"""Daily regional demand: negative binomial via Gamma–Poisson mixture (4.4)–(4.5)."""

from __future__ import annotations

import numpy as np

from ..rng import Streams, demand_stream


def nb_params(mu, c: float) -> tuple[np.ndarray, np.ndarray]:
    """r = 1/(c² − 1/μ), p = r/(r + μ) (4.4), vectorized over μ.

    E[D] = μ, σ[D] = c·μ. Requires c² > 1/μ (otherwise the variance would be below Poisson).
    """
    mu = np.asarray(mu, dtype=float)
    if np.any(c * c <= 1.0 / mu):
        raise ValueError(f"nb_params: c² = {c * c} must exceed 1/μ (min μ = {mu.min()})")
    r = 1.0 / (c * c - 1.0 / mu)
    p = r / (r + mu)
    return r, p


def sample_demand(rng: np.random.Generator, mu_row, c: float) -> np.ndarray:
    """D(k) for each mean μ(k) in mu_row: Λ ~ Gamma(r, μ/r), D ~ Poisson(Λ) (4.5)."""
    mu_row = np.asarray(mu_row, dtype=float)
    r, _ = nb_params(mu_row, c)
    lam = rng.gamma(r, mu_row / r)
    return rng.poisson(lam).astype(np.int64)


def demand_path(streams: Streams, mu: np.ndarray, c: float) -> np.ndarray:
    """D_i(k) for all regions and days; region i uses its own stream demand_i. Shape of mu."""
    return np.stack([sample_demand(streams[demand_stream(i)], row, c) for i, row in enumerate(mu)])
