"""One replication of the model: inputs → network → SimPy run → criteria."""

from __future__ import annotations

import simpy

from .config import Config
from .inputs.paths import InputPaths, build_inputs
from .model.network import Network, build_network
from .policies.base import Policy
from .rng import Streams
from .stats.metrics import Result, compute


def simulate(cfg: Config, policy: Policy, rep: int = 0, paths: InputPaths | None = None,
             check: bool = True) -> Network:
    """Run the model for T days and return the finished network (nodes, counters, collector).

    Pass the same `paths` to both policies of a replication (common random numbers); by default
    the inputs are drawn from the streams of (base_seed, rep).
    """
    if paths is None:
        paths = build_inputs(cfg, Streams(cfg.random.base_seed, rep))
    env = simpy.Environment()
    net = build_network(env, cfg, policy, paths, check)
    env.run(until=cfg.horizon.T)
    return net


def run_replication(cfg: Config, policy: Policy, rep: int = 0, paths: InputPaths | None = None,
                    check: bool = True) -> Result:
    """β, Ī, Ī_tr and counters of one replication over days T_w+1 … T."""
    return compute(simulate(cfg, policy, rep, paths, check).collector)
