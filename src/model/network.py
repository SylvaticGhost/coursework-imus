"""Network assembly: nodes, initial state, processes (sections 3.3, 4.5)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import simpy

from ..config import Config
from ..inputs.paths import InputPaths
from ..policies.base import Policy
from ..stats.collector import Collector
from ..stats.recorder import Recorder
from .nodes import CentralWarehouse, Warehouse
from .phases import ARRIVAL, wait_until


@dataclass
class Network:
    env: simpy.Environment
    cfg: Config
    paths: InputPaths
    policy: Policy
    cw: CentralWarehouse
    regions: list[Warehouse]
    collector: Collector
    W0: int                                  # all goods in the network at t = 0 (Д2.7)
    check: bool = True                       # run-time balance checks (3.6), (Д2.6)–(Д2.7)
    orders: dict[int, int] = field(default_factory=dict)   # regional orders of the current day
    n_daily_checks: int = 0                  # end-of-day balance checks (Д2.6)–(Д2.7) passed
    n_allocation_checks: int = 0             # allocation checks (3.6) passed
    n_shortage_days: int = 0                 # days with Σ q_i > CW stock (the allocation rule decides)
    recorder: Recorder | None = None         # opt-in daily trace, never changes the run


def initial_state(cfg: Config, paths: InputPaths) -> tuple[list[int], int, list[tuple[int, int]]]:
    """Initial state of report section 4.5 (see `InitialStateParams`).

    Returns (I_0,i for each region, I_0,CW, pipeline batches as (arrival day, quantity)).
    Pipeline residual times ≤ 0 mean the batch has already arrived and is part of I_0,CW.
    """
    init = cfg.initial
    mu0 = paths.mu[:, 0]
    regions = [int(round(m * init.region_cover_days)) for m in mu0]
    cw = int(round(mu0.sum() * init.cw_cover_days))
    batch = int(round(mu0.sum() * cfg.R_c))
    pipeline = [(int(r), batch) for r in paths.init_residual if r > 0]
    return regions, cw, pipeline


def _validate(cfg: Config, policy: Policy, paths: InputPaths) -> None:
    if paths.N != cfg.N or paths.T != cfg.horizon.T:
        raise ValueError(f"inputs have shape (N={paths.N}, T={paths.T}); "
                         f"config expects (N={cfg.N}, T={cfg.horizon.T})")
    if paths.n_reviews != -(-cfg.horizon.T // cfg.R_c):
        raise ValueError("inputs: number of CW review lead times does not match ⌈T / R_c⌉")
    if (np.asarray(paths.demand) < 0).any():
        raise ValueError("inputs: negative demand")


def build_network(env: simpy.Environment, cfg: Config, policy: Policy, paths: InputPaths,
                  check: bool = True, recorder: Recorder | None = None) -> Network:
    """Create the nodes, apply the initial state and start all processes on `env`."""
    from . import processes

    _validate(cfg, policy, paths)
    stock0, cw0, pipeline = initial_state(cfg, paths)
    cw = CentralWarehouse(cw0)
    regions = [Warehouse(i, s) for i, s in enumerate(stock0)]
    for _, qty in pipeline:
        cw.in_transit += qty
    net = Network(env=env, cfg=cfg, paths=paths, policy=policy, cw=cw, regions=regions,
                  collector=Collector(cfg, cw, regions),
                  W0=cw0 + sum(stock0) + sum(q for _, q in pipeline), check=check, recorder=recorder)
    if policy.review_period(cw) != cfg.R_c:
        raise ValueError(f"policy CW review period {policy.review_period(cw)} != R_c = {cfg.R_c}")
    for node in (cw, *regions):
        policy.init_node(node, cfg)
    for day, qty in pipeline:
        env.process(processes.deliver(net, cw, qty, day))
    for proc in (processes.demand, processes.control, processes.order, processes.allocate,
                 processes.record):
        env.process(proc(net))
    return net
