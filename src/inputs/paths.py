"""Input trajectories generated in advance for the whole horizon (common random numbers).

Demand and lead times are drawn before the SimPy run and stored in InputPaths. The model only
reads them by index: L_c by the number j of the weekly CW review, L_r and D by the day k. So each
review and each day has its own value regardless of how often a policy actually orders, and push
and pull see identical inputs in a replication (section 4.2, common random numbers).

Indexing contract for the model (all arrays are 0-based; the report's day k = 1..T is index d = k − 1):

* ``mu[i, d]``, ``demand[i, d]``: mean and realised demand of region i on day d = 0..T−1.
* ``Lr[i, d]``: delivery time (days) of a shipment dispatched to region i on day d, whether or not
  a policy actually ships on that day.
* ``Lc[j]``: ⌈L_c⌉ of the batch ordered at the j-th CW review, held on day d = j·R_c,
  j = 0..⌈T/R_c⌉−1 (R_c = ``Config.R_c``, the same for both policies).
* ``init_residual``: residual times of the initial CW pipeline, batches ordered on days −R_c,
  −2R_c, … (provisional assumption until the initial state is fixed in section 5).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from ..config import Config
from .calendar import mu_path
from .demand import demand_path
from .leadtime import sample_init_residual, sample_Lc, sample_Lr
from ..rng import Streams


@dataclass(frozen=True)
class InputPaths:
    mu: np.ndarray             # (N, T) float: μ_i(k) by (4.2)–(4.3)
    demand: np.ndarray         # (N, T) int:   D_i(k)
    Lc: np.ndarray             # (n_rev,) int: ⌈L_c⌉ for the j-th weekly CW review
    Lr: np.ndarray             # (N, T) int:   L_r,i for a shipment dispatched on day k
    init_residual: np.ndarray  # (n_init,) int: residual times of the initial CW pipeline

    def __post_init__(self) -> None:
        if self.mu.ndim != 2 or self.demand.shape != self.mu.shape or self.Lr.shape != self.mu.shape:
            raise ValueError("mu, demand and Lr must all have the same shape (N, T)")
        if self.Lc.ndim != 1 or self.init_residual.ndim != 1:
            raise ValueError("Lc and init_residual must be one-dimensional")
        for f in fields(self):
            getattr(self, f.name).setflags(write=False)

    @property
    def N(self) -> int:
        """Number of regions."""
        return self.mu.shape[0]

    @property
    def T(self) -> int:
        """Horizon length, days."""
        return self.mu.shape[1]

    @property
    def n_reviews(self) -> int:
        """Number of CW reviews that have an L_c value."""
        return len(self.Lc)

    def equals(self, other: "InputPaths") -> bool:
        return all(np.array_equal(getattr(self, f.name), getattr(other, f.name))
                   for f in fields(self))


def build_inputs(cfg: Config, streams: Streams) -> InputPaths:
    """Draw all input trajectories of one replication."""
    T = cfg.horizon.T
    d = cfg.demand
    mu = mu_path(d.mu, d.s_m, d.kappa, T)
    n_rev = -(-T // cfg.R_c)
    return InputPaths(
        mu=mu,
        demand=demand_path(streams, mu, d.c_cv),
        Lc=np.ceil(sample_Lc(streams, cfg.leadtime, n_rev)).astype(np.int64),
        Lr=sample_Lr(streams, cfg, T),
        init_residual=sample_init_residual(streams, cfg),
    )
