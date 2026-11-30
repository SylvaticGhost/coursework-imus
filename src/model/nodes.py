"""Warehouses: marking of the Petri-net fragments in Figures 4.1 and 4.2 (no policy logic here).

`on_hand` is P_stock, `in_transit` is the number of markers in unfinished firings of the delayed
transition (T_ship,i for a region, T_supply for the CW). Counters are lifetime counters (never
reset); the statistics module takes differences from the moment T_w.
"""

from __future__ import annotations


class Warehouse:
    """Regional warehouse i."""

    is_central = False

    def __init__(self, index: int, initial: int) -> None:
        self.index = index
        self.initial = initial            # I_0,i
        self.on_hand = initial            # M(P_stock,i)
        self.in_transit = 0               # M_τ(T_ship,i)
        self.demand_total = 0             # Σ_k D_i(k)
        self.sales = 0                    # M(P_sold,i)
        self.lost = 0                     # M(P_lost,i)
        self.received = 0                 # X_i(t)
        self.n_dispatches = 0             # firings of T_ship,i with x_i > 0
        self.state: dict = {}             # policy parameters (s, S or B)

    @property
    def IP(self) -> int:
        """Inventory position (4.10): on hand + in transit from the CW."""
        return self.on_hand + self.in_transit

    def sell(self, demand: int) -> None:
        """Daily demand: min(D, on_hand) is sold, the rest is lost (section 4.3)."""
        sold = min(demand, self.on_hand)
        self.on_hand -= sold
        self.demand_total += demand
        self.sales += sold
        self.lost += demand - sold

    def dispatch(self, qty: int) -> None:
        """A shipment of `qty` units leaves the CW (start of a T_ship,i firing)."""
        self.in_transit += qty
        self.n_dispatches += 1

    def receive(self, qty: int) -> None:
        """A shipment arrives (end of a T_ship,i firing)."""
        self.in_transit -= qty
        self.on_hand += qty
        self.received += qty


class CentralWarehouse:
    """Central warehouse (CW)."""

    is_central = True
    index = None

    def __init__(self, initial: int) -> None:
        self.initial = initial            # I_0,CW
        self.on_hand = initial            # M(P_stock,CW)
        self.in_transit = 0               # M_τ(T_supply)
        self.ordered = 0                  # Q_CW(t)
        self.n_orders = 0                 # firings of T_supply with q > 0
        self.state: dict = {}

    @property
    def IP(self) -> int:
        """Inventory position (4.11): on hand + in transit from the manufacturers."""
        return self.on_hand + self.in_transit

    def order(self, qty: int) -> None:
        """Order placed with the manufacturer (start of a T_supply firing)."""
        self.in_transit += qty
        self.ordered += qty
        self.n_orders += 1

    def receive(self, qty: int) -> None:
        """A batch arrives from the manufacturer (end of a T_supply firing)."""
        self.in_transit -= qty
        self.on_hand += qty

    def ship(self, qty: int) -> None:
        """Goods leave for a region."""
        self.on_hand -= qty
