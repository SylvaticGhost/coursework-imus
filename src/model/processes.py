"""SimPy processes: one daily process per phase plus one arrival process per shipment.

Mirrors the transition priorities of Table 4.3 (demand 6 → sale 5 → loss 4 → forecast/buffer 3 →
reviews 2 → CW dispatch 1) through the phase offsets of `phases.py`. Policy logic is reached only
through the `Policy` interface.
"""

from __future__ import annotations

from .invariants import check_allocation, check_daily, check_order
from .phases import ALLOCATE, ARRIVAL, CONTROL, DEMAND, ORDER, RECORD, wait_until


def deliver(net, node, qty: int, day: int):
    """A batch arrives on `day` (phase ARRIVAL) and is sellable on that day (events 1, 2)."""
    yield wait_until(net.env, day, ARRIVAL)
    node.receive(qty)


def demand(net):
    """Daily demand and sales of every region (event 3)."""
    for d in range(net.cfg.horizon.T):
        yield wait_until(net.env, d, DEMAND)
        for r in net.regions:
            r.sell(int(net.paths.demand[r.index, d]))


def control(net):
    """Forecast / buffer update (events 7, 8); the policy decides whether to act on day d."""
    for d in range(net.cfg.horizon.T):
        yield wait_until(net.env, d, CONTROL)
        for node in (net.cw, *net.regions):
            net.policy.control_update(node, d)


def order(net):
    """Inventory reviews and orders (events 4, 6). Region orders are kept for the allocation phase."""
    policy, cw, paths = net.policy, net.cw, net.paths
    R_c = net.cfg.R_c
    for d in range(net.cfg.horizon.T):
        yield wait_until(net.env, d, ORDER)
        net.orders = {}
        for r in net.regions:
            if d % policy.review_period(r) == 0:
                q = check_order(f"region {r.index}", policy.order_qty(r, d))
                if q > 0:
                    net.orders[r.index] = q
        if d % R_c == 0:
            q = check_order("CW", policy.order_qty(cw, d))
            if q > 0:
                cw.order(q)
                net.env.process(deliver(net, cw, q, d + int(paths.Lc[d // R_c])))


def allocate(net):
    """CW allocation and dispatch to the regions (event 5); the unfilled part is not carried over."""
    cw, paths = net.cw, net.paths
    for d in range(net.cfg.horizon.T):
        yield wait_until(net.env, d, ALLOCATE)
        if not net.orders:
            continue
        if sum(net.orders.values()) > cw.on_hand:
            net.n_shortage_days += 1
        x = net.policy.allocate(dict(net.orders), cw.on_hand, net.regions)
        if net.check:
            check_allocation(net.orders, x, cw.on_hand)
            net.n_allocation_checks += 1
        for i in net.orders:
            xi = int(x.get(i, 0))
            if xi > 0:
                cw.ship(xi)
                net.regions[i].dispatch(xi)
                net.env.process(deliver(net, net.regions[i], xi, d + int(paths.Lr[i, d])))


def record(net):
    """End-of-day snapshot (after all firings of the day)."""
    for d in range(net.cfg.horizon.T):
        yield wait_until(net.env, d, RECORD)
        if net.check:
            check_daily(net)
            net.n_daily_checks += 1
        net.collector.record(d)
        if net.recorder is not None:
            net.recorder.record(net, d)
