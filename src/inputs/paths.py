"""Input trajectories generated in advance for the whole horizon (common random numbers).

Demand and lead times are drawn before the SimPy run and stored in InputPaths. The model only
reads them by index: L_c by the number j of the weekly CW review, L_r and D by the day k. So each
review and each day has its own value regardless of how often a policy actually orders, and push
and pull see identical inputs in a replication.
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
        for f in fields(self):
            getattr(self, f.name).setflags(write=False)

    def equals(self, other: "InputPaths") -> bool:
        return all(np.array_equal(getattr(self, f.name), getattr(other, f.name))
                   for f in fields(self))


def build_inputs(cfg: Config, streams: Streams) -> InputPaths:
    """Draw all input trajectories of one replication."""
    T = cfg.horizon.T
    d = cfg.demand
    mu = mu_path(d.mu, d.s_m, d.kappa, T)
    n_rev = -(-T // cfg.push.R_c)
    return InputPaths(
        mu=mu,
        demand=demand_path(streams, mu, d.c_cv),
        Lc=np.ceil(sample_Lc(streams, cfg.leadtime, n_rev)).astype(np.int64),
        Lr=sample_Lr(streams, cfg, T),
        init_residual=sample_init_residual(streams, cfg),
    )
