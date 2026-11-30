"""Hand-computed verification cases (report chapter 6), shared by the tests and `verify`.

Every expected value here was worked out by hand or by an independent script that shares no code
with the model (see the test modules that use them). Keeping them in one place means the report
tables produced by `python -m src verify` and the tests can never drift apart.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import simpy

from ..config import DEFAULT, Config, HorizonParams, InitialStateParams
from ..inputs.calendar import mu_path
from ..inputs.paths import InputPaths
from ..model.network import Network, build_network
from ..policies.order_mean import OrderMean

# -- deterministic trajectory (TEST_PLAN "test_deterministic") -----------------------------------
# Constant demand, constant delivery times, "order the mean" policy. Initial state: regions hold 2 days
# of demand (24, 40, 60, 80), the CW 1.5 days (153); one pipeline batch of 7·102 = 714 units arrives on
# day 3 (a residual of −4 means "already arrived"). CW orders: 714 on day 0 (arrives day 5), 714 on day 7
# (arrives day 12), 612 on day 14 (arrives day 19). Day 1: CW has 51 < 102 and allocates ⌊q_i·51/102⌋ =
# (6, 10, 15, 20); day 2: the CW is empty; region 0 loses 6 + 12 units on days 3–4.
DET_MU = (12.0, 20.0, 30.0, 40.0)
DET_T, DET_T_W = 20, 8
DET_L_R = (2, 1, 1, 1)
DET_L_C = 5
DET_COLUMNS = ("cw_on_hand", "cw_in_transit", "r0_on_hand", "r0_in_transit", "r0_sales", "r0_lost")

# End-of-day state, days 0..19, in the order of DET_COLUMNS (cumulative sales and lost demand).
DET_EXPECTED = [
    (51, 1428, 12, 12, 12, 0),
    (0, 1428, 0, 18, 24, 0),
    (0, 1428, 0, 6, 36, 0),
    (612, 714, 0, 12, 42, 6),
    (510, 714, 0, 24, 42, 18),
    (1122, 0, 0, 24, 54, 18),
    (1020, 0, 0, 24, 66, 18),
    (918, 714, 0, 24, 78, 18),
    (816, 714, 0, 24, 90, 18),
    (714, 714, 0, 24, 102, 18),
    (612, 714, 0, 24, 114, 18),
    (510, 714, 0, 24, 126, 18),
    (1122, 0, 0, 24, 138, 18),
    (1020, 0, 0, 24, 150, 18),
    (918, 612, 0, 24, 162, 18),
    (816, 612, 0, 24, 174, 18),
    (714, 612, 0, 24, 186, 18),
    (612, 612, 0, 24, 198, 18),
    (510, 612, 0, 24, 210, 18),
    (1020, 0, 0, 24, 222, 18),
]
# Criteria over K = days T_w+1 … T (|K| = 12): Ī = mean CW stock of days 8..19 (regions end each day
# empty), Ī_tr = 7284 unit-days / 12, no lost demand inside K.
DET_CRITERIA = {"days": 12, "I_mean": 782.0, "I_tr": 607.0, "beta": 1.0, "lost": 0, "n_orders_cw": 1}


def det_setup() -> tuple[Config, InputPaths]:
    cfg = replace(DEFAULT,
                  demand=replace(DEFAULT.demand, mu=DET_MU, kappa=0.0),
                  horizon=HorizonParams(T=DET_T, T_w=DET_T_W),
                  initial=InitialStateParams(region_cover_days=2.0, cw_cover_days=1.5))
    mu = mu_path(DET_MU, cfg.demand.s_m, 0.0, DET_T)
    paths = InputPaths(
        mu=mu,
        demand=np.rint(mu).astype(np.int64),
        Lc=np.full(-(-DET_T // cfg.R_c), DET_L_C, dtype=np.int64),
        Lr=np.tile(np.array(DET_L_R, dtype=np.int64)[:, None], (1, DET_T)),
        init_residual=np.array([3, -4], dtype=np.int64),
    )
    return cfg, paths


def det_trace() -> tuple[Network, list[tuple[int, ...]]]:
    """Run the deterministic scenario day by day (just after RECORD) and read the nodes."""
    cfg, paths = det_setup()
    env = simpy.Environment()
    net = build_network(env, cfg, OrderMean(cfg), paths)
    rows = []
    for d in range(DET_T):
        env.run(until=d + 0.95)
        r0 = net.regions[0]
        rows.append((net.cw.on_hand, net.cw.in_transit, r0.on_hand, r0.in_transit, r0.sales, r0.lost))
    env.run(until=DET_T)
    return net, rows


# -- control rules on hand-made inputs (TEST_PLAN test_forecast, test_push, test_pull, test_allocation,
#    test_dbm) ------------------------------------------------------------------------------------
# Holt–Winters (4.17)–(4.21): m = 2, a = b = g = ω = 1/2, ℓ_0 = 100, c = (1.2; 0.8), y = (132; 72; 126).
HW_TOY = dict(level=100.0, season=[1.2, 0.8], a=0.5, b=0.5, g=0.5, omega=0.5)
HW_Y = (132, 72, 126)
# state after each week: (one-step forecast, ℓ, u, c_0, c_1, MAD)
HW_HAND = [
    (120.0, 105.0, 2.5, 1.2285714285714286, 0.8, 6.0),
    (86.0, 98.75, -1.875, 1.2285714285714286, 0.7645569620253164, 10.0),
    (119.01785714285714, 99.71656976744185, -0.45421511627906974,
     1.2460764000957865, 0.7645569620253164, 8.491071428571429),
]

# push s, S at the start (MAD_0 = 0), k = 2, a = 0.2, b = 0.05, g = 0.1; node None = CW
PUSH_HAND_K = 2.0
PUSH_HAND_ABG = dict(a=0.2, b=0.05, g=0.1)
PUSH_HAND_LEVELS = {1: (2098, 3934), 0: (2508, 4356), None: (106817, 112318)}

# pull B_0, B_min (2.3), (4.26)–(4.27) at f = 1.2; node None = CW
PULL_HAND_F = 1.2
PULL_HAND_BUFFERS = {1: (909, 757), 0: (1143, 953), None: (139128, 115940)}

# allocation under CW shortage
ALLOC_PUSH_ORDERS = {0: 12, 1: 20, 2: 30, 3: 40}
ALLOC_PUSH_STOCK = 51
ALLOC_PUSH_EXPECTED = {0: 6, 1: 10, 2: 15, 3: 20}           # ⌊q_i·51/102⌋ (4.25)
ALLOC_PULL_B = (100, 100, 100, 100)
ALLOC_PULL_IP = (50, 60, 70, 80)                              # penetration 0.5, 0.4, 0.3, 0.2
ALLOC_PULL_STOCK = 100
ALLOC_PULL_EXPECTED = {0: 50, 1: 40, 2: 10, 3: 0}             # q = B − IP = (50, 40, 30, 20), (4.31)
ALLOC_PULL_TIE_IP = (60, 60, 80, 80)                          # regions 0 and 1 tie at 0.4
ALLOC_PULL_TIE_STOCK = 50
ALLOC_PULL_TIE_EXPECTED = {0: 40, 1: 10, 2: 0, 3: 0}          # the lower index first

# DBM (4.29)–(4.30): B = 300, B_min = 150, W = 7, θ_R = 0.5, k_G = 2, step 1/3
DBM_B, DBM_B_MIN, DBM_W = 300, 150, 7
DBM_RED, DBM_GREEN = 50, 250                                  # stock clearly in the red / green zone
DBM_RED_DAY, DBM_RED_B = 4, 400                               # 4th red day of 7: ⌈4/3·300⌉
DBM_GREEN_DAY, DBM_GREEN_B = 14, 200                          # 14 green days in a row: ⌊2/3·300⌋
DBM_ALLOWANCE, DBM_ALLOWANCE_STOCK = 150, 60                  # CW variant: 60 of 150 in hand is yellow


def pull_region_stubs(B, IP):
    """Minimal region objects for `Pull.allocate`: a buffer B and an inventory position IP."""
    return [SimpleNamespace(state={"dbm": SimpleNamespace(B=b)}, IP=ip) for b, ip in zip(B, IP)]
