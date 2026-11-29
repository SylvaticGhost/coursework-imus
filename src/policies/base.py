from abc import ABC


class Policy(ABC):
    name: str
    def init_node(self, node, cfg) -> None: ...            # s, S or B0 at start
    def review_period(self, node) -> int: ...              # push: 7; pull: 1 (region) or 7 (CW)
    def control_update(self, node, k: int) -> None: ...    # T_forecast or T_DBM, phase 0.2
    def order_qty(self, node, k: int) -> int: ...          # q(M), phase 0.3
    def allocate(self, orders: dict[int, int], cs_on_hand: int,
                 regions) -> dict[int, int]: ...           # x(M), phase 0.4
