"""Calibration of the control parameter to the target fill rate, report (4.35).

    θ* = arg min Ī(θ)   subject to   β(θ) ≥ β*,   θ = k (push) or f (pull).

β and Ī grow with θ, so θ* is the root of β(θ) = β*, found by bisection. β and Ī are averages over
n replications; every iteration reuses the same input trajectories (common random numbers), and the
same `paths` may be given to both policies.

`bisect_smallest` returns the *feasible* end of the final bracket, so β(θ*) ≥ β* holds even though
the simulated β is monotone in θ only up to noise. If β* is already reached at the lower end of the
range the result has status `LOWER_BOUND` (the root lies outside the admissible range of θ: k ≥ 0,
f ≥ 1); it is reported, never extrapolated.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from statistics import fmean
from typing import Callable, Iterable

from ..config import Config
from ..inputs.paths import InputPaths, build_inputs
from ..rng import Streams
from ..run import run_replication
from ..stats.metrics import Result
from .policies import POLICIES, make_policy, policy_spec, with_theta  # noqa: F401  (POLICIES re-exported)


class CalibrationError(RuntimeError):
    """The target fill rate cannot be reached inside the bracket."""


class Status(Enum):
    ROOT = "root"                    # β(lo) < β* ≤ β(hi), bracket narrowed to the tolerance
    LOWER_BOUND = "lower_bound"      # β(lo) ≥ β*: the admissible range already meets the target


@dataclass(frozen=True)
class Evaluation:
    """Criteria at one value of θ, averaged over the replications."""

    theta: float
    beta: float
    I_mean: float
    results: tuple[Result, ...]


@dataclass(frozen=True)
class Calibration:
    policy: str
    parameter: str                   # "k" or "f"
    theta: float                     # θ*
    target: float                    # β*
    status: Status
    evaluation: Evaluation           # criteria at θ*
    trace: tuple[Evaluation, ...]    # every evaluation in order (convergence table)


def build_paths(cfg: Config, n_rep: int) -> list[InputPaths]:
    """Input trajectories of replications 0 … n_rep−1 (common random numbers across θ and policies)."""
    return [build_inputs(cfg, Streams(cfg.random.base_seed, rep)) for rep in range(n_rep)]


def evaluate(cfg: Config, policy: str, theta: float, paths: list[InputPaths]) -> Evaluation:
    """β(θ) and Ī(θ) of `policy` averaged over the replications whose inputs are in `paths`."""
    cfg = with_theta(cfg, policy, theta)
    results = tuple(run_replication(cfg, make_policy(cfg, policy), rep=rep, paths=p)
                    for rep, p in enumerate(paths))
    return Evaluation(theta=theta, beta=fmean(r.beta for r in results),
                      I_mean=fmean(r.I_mean for r in results), results=results)


def bisect_smallest(response: Callable[[float], Evaluation], target: float, lo: float, hi: float,
                    tol: float) -> tuple[Status, Evaluation, list[Evaluation]]:
    """Smallest θ in [lo, hi] (up to `tol`) with response(θ).beta ≥ target, for a response monotone in θ.

    Returns (status, evaluation at θ*, all evaluations in order). Raises `CalibrationError` if
    even `hi` misses the target.
    """
    if not lo < hi or tol <= 0:
        raise ValueError("bisection: requires lo < hi and tol > 0")
    trace = [response(lo)]
    if trace[0].beta >= target:
        return Status.LOWER_BOUND, trace[0], trace
    best = response(hi)
    trace.append(best)
    if best.beta < target:
        raise CalibrationError(f"target β* = {target} is not reached at the upper end of the range "
                               f"(θ = {hi}: β = {best.beta:.4f})")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        ev = response(mid)
        trace.append(ev)
        if ev.beta >= target:
            hi, best = mid, ev
        else:
            lo = mid
    return Status.ROOT, best, trace


def calibrate(cfg: Config, policy: str, paths: list[InputPaths] | None = None, n_rep: int | None = None,
              lo: float | None = None, hi: float | None = None, tol: float | None = None) -> Calibration:
    """θ* of (4.35) for `policy` ("push" or "pull") at β* = `cfg.horizon.beta_target`.

    Defaults come from `cfg.calibration`; `paths` (inputs of the replications) are built once when
    omitted. Push needs a, b, g to be set in `cfg`.
    """
    _, parameter, _ = policy_spec(policy)
    cal = cfg.calibration
    default_lo, default_hi = getattr(cal, f"{parameter}_range")
    lo = default_lo if lo is None else lo
    hi = default_hi if hi is None else hi
    tol = cal.tol if tol is None else tol
    if paths is None:
        n = cal.n_rep if n_rep is None else n_rep
        if n < 1:
            raise ValueError("n_rep: at least one replication")
        paths = build_paths(cfg, n)
    elif not paths:
        raise ValueError("paths: at least one replication")
    status, best, trace = bisect_smallest(lambda theta: evaluate(cfg, policy, theta, paths),
                                          cfg.horizon.beta_target, lo, hi, tol)
    return Calibration(policy=policy, parameter=parameter, theta=best.theta,
                       target=cfg.horizon.beta_target, status=status, evaluation=best, trace=tuple(trace))


# -- persistence: k and f are `None` in the config until calibrated -------------------------------
@dataclass(frozen=True)
class SavedCalibration:
    """What `run` needs from a calibration: the policy, θ* and how it was obtained."""

    policy: str
    parameter: str
    theta: float
    status: str
    target: float
    beta: float
    I_mean: float
    n_rep: int


def save_calibrations(cals: Iterable[Calibration], path: Path) -> None:
    """Write the calibrations (one entry per policy) as JSON."""
    rows = [asdict(SavedCalibration(c.policy, c.parameter, c.theta, c.status.value, c.target,
                                    c.evaluation.beta, c.evaluation.I_mean, len(c.evaluation.results)))
            for c in cals]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def load_calibrations(path: Path) -> dict[str, SavedCalibration]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    saved = {r["policy"]: SavedCalibration(**r) for r in rows}
    for name, s in saved.items():
        if policy_spec(name)[1] != s.parameter:
            raise ValueError(f"{path}: policy {name!r} is calibrated by {policy_spec(name)[1]!r}, "
                             f"found {s.parameter!r}")
    return saved


def apply_calibrations(cfg: Config, saved: dict[str, SavedCalibration]) -> Config:
    """`cfg` with k and/or f set from the saved calibrations; other fields are untouched."""
    for name, s in saved.items():
        cfg = with_theta(cfg, name, s.theta)
    return cfg
