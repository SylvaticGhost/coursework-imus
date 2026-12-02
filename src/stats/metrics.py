"""Performance criteria (3.14)–(3.15), section 3.6 computed from a finished run."""

from __future__ import annotations

from dataclasses import dataclass

from .collector import Collector

NAN = float("nan")


@dataclass(frozen=True)
class Result:
    beta: float                       # fill rate of the network (3.14)
    beta_region: tuple[float, ...]    # β_i (3.14)
    I_mean: float                     # mean on-hand inventory of the network (3.15)
    I_cw: float                       # mean on-hand inventory of the CW
    I_region: tuple[float, ...]       # mean on-hand inventory of each region
    I_tr: float                       # mean in-transit inventory (section 3.6), reported separately
    lost: int                         # lost demand over K, units
    demand: int                       # total demand over K, units
    n_orders_cw: int                  # CW orders with q > 0 over K
    n_dispatches: tuple[int, ...]     # shipments to each region with x_i > 0 over K
    days: int                         # |K|


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else NAN


def compute(c: Collector) -> Result:
    """β, β_i, Ī, Ī_tr over the observation interval K (call after the run has finished)."""
    if c.baseline is None or c.days == 0:
        raise ValueError("observation interval K is empty: the run must pass T_w and end after it")
    b = c.baseline
    sales = [r.sales - s0 for r, s0 in zip(c.regions, b.sales)]
    lost = [r.lost - l0 for r, l0 in zip(c.regions, b.lost)]
    I_region = tuple(s / c.days for s in c.sum_region)
    I_cw = c.sum_cw / c.days
    return Result(
        beta=_ratio(sum(sales), sum(sales) + sum(lost)),
        beta_region=tuple(_ratio(s, s + l) for s, l in zip(sales, lost)),
        I_mean=I_cw + sum(I_region),
        I_cw=I_cw,
        I_region=I_region,
        I_tr=c.sum_transit / c.days,
        lost=sum(lost),
        demand=sum(sales) + sum(lost),
        n_orders_cw=c.cw.n_orders - b.cw_orders,
        n_dispatches=tuple(r.n_dispatches - d0 for r, d0 in zip(c.regions, b.region_dispatches)),
        days=c.days,
    )
