"""Intra-day phase offsets (report Table 3.2, section 4.3 transition priorities).

SimPy time is `day + phase`. Within a day the order is fixed, so a run is fully determined by its
seeds: arrivals, demand and sales, forecast / buffer update, inventory review and orders, CW
allocation and dispatch, end-of-day record. Goods that arrive on day k can be sold on day k; an
order placed on day k arrives no earlier than day k + 1.
"""

from __future__ import annotations

import simpy

ARRIVAL = 0.0    # shipments reach the CW and the regions
DEMAND = 0.1     # daily demand, sales, lost sales
CONTROL = 0.2    # forecast / s,S update (push); nothing for pull (static buffer)
ORDER = 0.3      # inventory review, order quantity q
ALLOCATE = 0.4   # CW allocation x_i and dispatch to regions
RECORD = 0.9     # end-of-day snapshot for the statistics


def wait_until(env: simpy.Environment, day: int, phase: float) -> simpy.Event:
    """Event that fires at model time `day + phase`.

    The day number is passed by the caller (never derived from `env.now`), so floating-point error
    in `env.now` cannot move an event to another day.
    """
    return env.timeout(max(day + phase - env.now, 0.0))
