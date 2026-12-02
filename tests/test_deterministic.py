"""Hand-computed trajectory (report section 5, TEST_PLAN "test_deterministic").

Constant demand D = (12, 20, 30, 40) per day, constant delivery times (L_r = 2 days to region 0,
1 day to the others), constant L_c = 5, "order the mean" policy, T = 20, T_w = 8. The expected
tables below were worked out by hand (and cross-checked with an independent day-by-day loop that
shares no code with the model); they are literals in `src/experiment/cases.py` (shared with `python -m src verify`), not produced by the model.

Initial state: regions hold 2 days of demand (24, 40, 60, 80), the CW 1.5 days (153); the initial
pipeline holds one batch of 7·102 = 714 units arriving on day 3 (a second residual of −4 means "already
arrived" and is ignored). CW orders: 714 on day 0 (arrives day 5), 714 on day 7 (arrives day 12),
612 on day 14 (only 6 days of demand remain in the horizon; arrives day 19).

Story of the first days: day 0 the CW (153) covers the orders (102); day 1 it has 51 < 102 and
allocates proportionally, ⌊q_i·51/102⌋ = (6, 10, 15, 20); day 2 the CW is empty and nothing ships;
the pipeline batch arrives on day 3.
"""

import numpy as np

from src.experiment.cases import (DET_EXPECTED as EXPECTED, DET_T as T, DET_T_W as T_W,
                                  det_trace as _trace)
from src.stats.metrics import compute


# 1 ------------------------------------------------------------------------------------------
def test_hand_trajectory():
    _, rows = _trace()
    assert rows == EXPECTED


# 2 ------------------------------------------------------------------------------------------
def test_arrival_timing():
    _, rows = _trace()
    # CW order of day 0 with L_c = 5: still in transit at the end of day 4, arrived on day 5
    assert rows[4][1] == 714 and rows[5][1] == 0
    assert rows[5][0] == rows[4][0] + 714 - 102       # arrival on day 5, then that day's dispatch
    # region 0: dispatched on day 3 with L_r = 2, in transit at the end of day 4, arrives on day 5
    assert rows[3][3] == 12 and rows[4][3] == 24
    # goods arriving on day 5 are sold on day 5: region 0 had 0 on hand at the end of day 4
    assert rows[4][2] == 0 and rows[5][4] - rows[4][4] == 12 and rows[5][2] == 0
    # an order placed on day k never arrives on day k: region 0, day 0 order is still in transit on day 0
    assert rows[0][3] == 12 and rows[0][2] == 12      # 24 − 12 sold, 12 in transit


# 3 ------------------------------------------------------------------------------------------
def test_sales_lost_and_beta():
    net, rows = _trace()
    assert [r.lost for r in net.regions][0] == 18 == rows[-1][5]
    # warm-up shortage (days 1..4) happened, but K = days 8..19 has no lost sales
    assert sum(r.lost for r in net.regions) == 63
    res = compute(net.collector)
    assert res.lost == 0 and res.beta == 1.0 and res.beta_region == (1.0,) * 4
    assert res.demand == 12 * 102                      # |K| days of constant demand
    assert all(r.demand_total == r.sales + r.lost for r in net.regions)   # (Д2.6)


# 4 ------------------------------------------------------------------------------------------
def test_statistics_reset_at_Tw():
    net, rows = _trace()
    res = compute(net.collector)
    assert res.days == T - T_W == 12
    # Ī over days T_w+1 … T only: CW stock of days 8..19, regions are empty at the end of each day
    cw_K = [r[0] for r in rows[T_W:]]
    assert res.I_cw == np.mean(cw_K) == 782.0
    assert res.I_region == (0.0, 0.0, 0.0, 0.0) and res.I_mean == 782.0
    assert res.I_cw != np.mean([r[0] for r in rows])  # the whole-run mean would differ
    assert res.I_tr == 607.0                           # 7284 unit-days of transit over 12 days
    assert res.n_orders_cw == 1                        # only the day-14 order falls inside K
    assert res.n_dispatches == (12,) * 4
