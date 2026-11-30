"""Dynamic Buffer Management: buffer zones (4.29) and the "too much red / too much green" rule (4.30).

`BufferManager` is a plain state machine for one buffer (a region or the CW); it knows nothing about
the network. The pull policy calls `update(on_hand)` once a day in the CONTROL phase (transition T_DBM,
Table 4.3 priority 3, before the reviews).

Zone (4.29): penetration ρ = (B − M) / B, M = stock on hand. Green ρ < 1/3, yellow 1/3 ≤ ρ < 2/3,
red ρ ≥ 2/3. Rule (4.30), W = window length:
  * n_R = red days among the last W days; n_R ≥ θ_R·W   →  B ← ⌈(1 + step)·B⌉   ("too much red");
  * n_G = consecutive green days;          n_G ≥ k_G·W  →  B ← max(⌊(1 − step)·B⌋, B_min)  ("too much green").
After a change both counters are cleared and B is frozen for W days (cool-down).

All comparisons are exact: edges, step and θ_R are converted to `Fraction`, so ⌈4/3·B⌉ and the zone
edges carry no floating-point error.

The counters keep counting during the cool-down; only the change itself is suppressed (days
c+1 … c+W after a change on day c), as stated in report section 4.5 after (4.30).
"""

from __future__ import annotations

from collections import deque
from enum import Enum
from fractions import Fraction
from math import ceil, floor

from ..config import PullParams


class Zone(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


def _exact(x: float) -> Fraction:
    """A configuration number as an exact fraction (1/3 stays 1/3)."""
    return Fraction(x).limit_denominator()


class BufferManager:
    """Buffer size B and its DBM counters for one node."""

    def __init__(self, B0: int, B_min: int, W: int, pull: PullParams) -> None:
        if B_min < 1 or B0 < B_min:
            raise ValueError(f"buffer: requires 1 <= B_min <= B0, got B_min={B_min}, B0={B0}")
        if W < 1:
            raise ValueError("W: the observation window must be at least one day")
        self.B = B0
        self.B_min = B_min
        self.W = W
        self._yellow = _exact(pull.yellow_from)
        self._red = _exact(pull.red_from)
        self._step = _exact(pull.buffer_step)
        self._theta_R = _exact(pull.theta_R)
        self._k_G = pull.k_G
        self._enabled = pull.dbm_enabled
        self._red_days: deque[bool] = deque(maxlen=W)      # red flag of each of the last W days
        self.n_G = 0                                       # consecutive green days
        self._cooldown = 0                                 # days left in which B cannot change

    @property
    def n_R(self) -> int:
        """Red days among the last W days."""
        return sum(self._red_days)

    def zone(self, on_hand: int, allowance: int = 0) -> Zone:
        """Zone of the stock `on_hand` against the on-hand part of the buffer, B − `allowance` (4.29).

        `allowance` is the part of the buffer expected to be in transit; it is 0 for the regions and
        A_CW(k) for the CW (section 4.5, text after (4.29)), so the CW zone compares on-hand stock with the buffer in hand.
        """
        B_on = self.B - allowance
        if B_on < 1:
            raise ValueError(f"buffer in hand B − allowance = {B_on} < 1")
        rho = Fraction(B_on - on_hand, B_on)
        if rho >= self._red:
            return Zone.RED
        if rho < self._yellow:
            return Zone.GREEN
        return Zone.YELLOW

    def update(self, on_hand: int, allowance: int = 0) -> Zone:
        """One day of T_DBM: classify the zone, update the counters, apply (4.30) if allowed."""
        zone = self.zone(on_hand, allowance)
        self._red_days.append(zone is Zone.RED)
        self.n_G = self.n_G + 1 if zone is Zone.GREEN else 0
        if not self._enabled:
            return zone
        if self._cooldown > 0:
            self._cooldown -= 1
            return zone
        if self.n_R >= self._theta_R * self.W:
            self._change(ceil((1 + self._step) * self.B))
        elif self.n_G >= self._k_G * self.W:
            self._change(max(floor((1 - self._step) * self.B), self.B_min))
        return zone

    def _change(self, new_B: int) -> None:
        self.B = int(new_B)
        self._red_days.clear()
        self.n_G = 0
        self._cooldown = self.W
