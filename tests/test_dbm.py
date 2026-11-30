"""Dynamic Buffer Management (report (4.29)–(4.30), TEST_PLAN "test_dbm").

`BufferManager` is tested on its own with hand-made stock sequences. Default parameters:
θ_R = 0.5, k_G = 2, step 1/3, zone edges 1/3 and 2/3.
"""

import pytest

from src.config import DEFAULT, PullParams
from src.policies.dbm import BufferManager, Zone

PULL = DEFAULT.pull
B0, B_MIN, W = 300, 150, 7
RED, YELLOW, GREEN = 50, 150, 250          # on-hand stock that is clearly in each zone of B = 300


def _bm(B=B0, B_min=B_MIN, W=W, pull=PULL):
    return BufferManager(B, B_min, W, pull)


def _feed(bm, stocks):
    for m in stocks:
        bm.update(m)


# 1 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("on_hand, zone", [
    (300, Zone.GREEN), (201, Zone.GREEN),          # ρ = 0 … 0.33
    (200, Zone.YELLOW),                            # ρ = 1/3 exactly: yellow starts
    (101, Zone.YELLOW),
    (100, Zone.RED),                               # ρ = 2/3 exactly: red starts
    (0, Zone.RED),
    (450, Zone.GREEN),                             # above the buffer: ρ < 0
])
def test_zone_edges(on_hand, zone):
    assert _bm().zone(on_hand) == zone


def test_zone_edges_exact_for_awkward_buffer():
    bm = _bm(B=301, B_min=1)
    assert bm.zone(200) == Zone.YELLOW             # ρ = 101/301 ≥ 1/3 (B/3 = 100.33)
    assert bm.zone(201) == Zone.GREEN              # ρ = 100/301 < 1/3
    assert bm.zone(100) == Zone.RED                # ρ = 201/301 ≥ 2/3 (2B/3 = 200.67)
    assert bm.zone(101) == Zone.YELLOW             # ρ = 200/301 < 2/3


# 2 ------------------------------------------------------------------------------------------
def test_zone_against_the_buffer_in_hand():
    """CW variant of (4.29): penetration relative to B − A (allowance = expected pipeline)."""
    bm = _bm()                                             # B = 300, allowance 150 → buffer in hand 150
    for on_hand, zone in [(150, Zone.GREEN), (101, Zone.GREEN), (100, Zone.YELLOW),
                          (51, Zone.YELLOW), (50, Zone.RED), (0, Zone.RED)]:
        assert bm.zone(on_hand, allowance=150) is zone
    assert bm.zone(150) is bm.zone(150, allowance=0) is Zone.YELLOW
    with pytest.raises(ValueError):
        bm.zone(10, allowance=300)                         # nothing left in hand


def test_allowance_stops_the_red_ratchet():
    """Stock 60 of B = 300 is red against the whole buffer but yellow against 150 in hand."""
    whole, in_hand = _bm(), _bm()
    for _ in range(2 * W):
        whole.update(60)
        in_hand.update(60, allowance=150)
    assert whole.B > B0
    assert in_hand.B == B0 and in_hand.n_R == 0


def test_too_much_red_needs_four_red_days_of_seven():
    bm = _bm()
    _feed(bm, [RED] * 3 + [YELLOW] * 3)
    assert bm.B == B0 and bm.n_R == 3              # 3 < θ_R·W = 3.5
    bm.update(RED)
    assert bm.B == 400                             # n_R = 4 ≥ 3.5 → ⌈4/3·300⌉


def test_red_window_slides():
    bm = _bm()
    _feed(bm, [RED] * 3 + [YELLOW] * 4)            # the three red days are about to leave the window
    assert bm.n_R == 3
    _feed(bm, [YELLOW] * 3)
    assert bm.n_R == 0
    _feed(bm, [RED] * 3)
    assert bm.B == B0                              # 3 red among the last 7, not 6
    bm.update(RED)
    assert bm.B == 400


@pytest.mark.parametrize("B, expected", [(300, 400), (301, 402), (302, 403), (5, 7), (1000, 1334)])
def test_increase_rounds_up(B, expected):
    bm = _bm(B=B, B_min=1)
    _feed(bm, [0] * 4)
    assert bm.B == expected                        # ⌈4/3·B⌉ without float error


# 3 ------------------------------------------------------------------------------------------
def test_too_much_green_after_exactly_two_windows():
    bm = _bm()
    _feed(bm, [GREEN] * (2 * W - 1))
    assert bm.B == B0 and bm.n_G == 2 * W - 1
    bm.update(GREEN)
    assert bm.B == 200                             # n_G = 14 ≥ k_G·W → ⌊2/3·300⌋


def test_non_green_day_resets_the_green_streak():
    bm = _bm()
    _feed(bm, [GREEN] * (2 * W - 1) + [YELLOW] + [GREEN] * (2 * W - 1))
    assert bm.B == B0 and bm.n_G == 2 * W - 1
    bm.update(GREEN)
    assert bm.B == 200


@pytest.mark.parametrize("B, B_min, expected", [(301, 1, 200), (302, 1, 201), (300, 250, 250), (300, 300, 300)])
def test_decrease_rounds_down_and_respects_B_min(B, B_min, expected):
    bm = _bm(B=B, B_min=B_min)
    _feed(bm, [10 * B] * (2 * W))
    assert bm.B == expected                        # max(⌊2/3·B⌋, B_min)


# 4 ------------------------------------------------------------------------------------------
def test_cooldown_blocks_changes_for_W_days_and_resets_counters():
    bm = _bm()
    _feed(bm, [RED] * 4)
    assert bm.B == 400 and bm.n_R == 0 and bm.n_G == 0           # counters cleared
    _feed(bm, [RED] * W)                                         # days c+1 … c+W: still red, no change
    assert bm.B == 400 and bm.n_R == W
    bm.update(RED)                                               # first day after the cool-down
    assert bm.B == 534                                           # ⌈4/3·400⌉, the counters kept counting


def test_cooldown_applies_after_decrease_too():
    bm = _bm()
    _feed(bm, [GREEN] * (2 * W))
    assert bm.B == 200
    _feed(bm, [RED] * W)                                         # a red week right after a change
    assert bm.B == 200
    bm.update(RED)
    assert bm.B == 267                                           # ⌈4/3·200⌉


# 5 ------------------------------------------------------------------------------------------
def test_regional_and_cw_windows_from_config():
    assert [DEFAULT.W_region(i) for i in range(4)] == [7, 7, 7, 7]     # max(⌈T_rep⌉, 7)
    assert DEFAULT.W_cw == 118                                        # ⌈7 + 110.38⌉
    bm = _bm(W=118)
    _feed(bm, [GREEN] * (2 * 118 - 1))
    assert bm.B == B0
    bm.update(GREEN)
    assert bm.B == 200


def test_invalid_arguments():
    with pytest.raises(ValueError):
        BufferManager(100, 200, W, PULL)            # B_0 < B_min
    with pytest.raises(ValueError):
        BufferManager(100, 0, W, PULL)              # B_min < 1
    with pytest.raises(ValueError):
        BufferManager(100, 50, 0, PULL)             # empty window
    with pytest.raises(ValueError):
        PullParams(f=0.5)                           # f ≥ 1 (2.3)
    with pytest.raises(ValueError):
        PullParams(yellow_from=0.7, red_from=0.6)
