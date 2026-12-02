"""Executable balance checks (3.6), (Д2.6)–(Д2.7); they raise instead of printing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from .network import Network


class InvariantError(AssertionError):
    """A balance invariant or an allocation constraint is violated."""


def _is_int(x) -> bool:
    try:
        return int(x) == x
    except (TypeError, ValueError):
        return False


def check_order(node_name: str, q) -> int:
    """An order quantity must be a non-negative integer."""
    if not _is_int(q) or q < 0:
        raise InvariantError(f"{node_name}: order quantity {q!r} is not a non-negative integer")
    return int(q)


def check_allocation(orders: Mapping[int, int], x: Mapping[int, int], cw_on_hand: int) -> None:
    """Constraints (3.6): 0 ≤ x_i ≤ q_i and Σ x_i ≤ M(P_stock,CW); x_i are integers."""
    for i, q in orders.items():
        xi = x.get(i, 0)
        if not _is_int(xi) or not 0 <= xi <= q:
            raise InvariantError(f"allocation (3.6): x_{i} = {xi!r} outside [0, q_{i} = {q}]")
    unknown = set(x) - set(orders)
    if any(x[i] != 0 for i in unknown):
        raise InvariantError(f"allocation (3.6): shipment to regions without orders {sorted(unknown)}")
    total = sum(x.get(i, 0) for i in orders)
    if total > cw_on_hand:
        raise InvariantError(f"allocation (3.6): Σx = {total} exceeds CW stock {cw_on_hand}")


def check_daily(net: "Network") -> None:
    """Regional balance (Д2.6), network balance (Д2.7), integrality and sign."""
    cw = net.cw
    for r in net.regions:
        if r.initial + r.received != r.on_hand + r.sales:
            raise InvariantError(
                f"(Д2.6) region {r.index}: I0 {r.initial} + received {r.received} "
                f"!= on_hand {r.on_hand} + sales {r.sales}")
        if r.demand_total != r.sales + r.lost:
            raise InvariantError(
                f"(Д2.6) region {r.index}: demand {r.demand_total} != sales {r.sales} + lost {r.lost}")
    stock = (cw.on_hand + sum(r.on_hand for r in net.regions)
             + cw.in_transit + sum(r.in_transit for r in net.regions)
             + sum(r.sales for r in net.regions))
    if stock != net.W0 + cw.ordered:
        raise InvariantError(f"(Д2.7): network total {stock} != W0 {net.W0} + Q_CW {cw.ordered}")
    for node in (cw, *net.regions):
        for name in ("on_hand", "in_transit"):
            v = getattr(node, name)
            if not _is_int(v) or v < 0:
                raise InvariantError(f"{name} of {type(node).__name__} = {v!r}: must be an integer >= 0")
