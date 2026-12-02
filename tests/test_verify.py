"""Report tables of chapter 5 (`experiment/verify.py`, TEST_PLAN "test_verify"): every hand case and
every mutation must show "так" (expected = obtained); the invariant table counts every check."""

from dataclasses import replace

from src.config import DEFAULT, HorizonParams
from src.experiment.policies import with_theta
from src.experiment.verify import MATCH, Verifier

CFG = with_theta(with_theta(DEFAULT, "push", 0.0), "pull", 1.0)


def _all_match(table):
    _, rows = table
    assert rows and all(row[-1] == MATCH for row in rows), [r for r in rows if r[-1] != MATCH]


def test_hand_tables_match():
    v = Verifier(CFG)
    _all_match(v.deterministic_table())
    _all_match(v.criteria_table())
    _all_match(v.rules_table())


def test_every_mutation_is_caught_on_its_day():
    _all_match(Verifier(CFG).mutation_table())


def test_invariant_table_counts_every_check():
    short = replace(CFG, horizon=HorizonParams(T=400, T_w=100), verify=replace(CFG.verify, n0=2))
    v = Verifier(short)
    v.replicate(short, "push", 2, "push")
    v.replicate(short, "pull", 2, "pull")
    v.replicate(short, "push", 2, "push")            # cached: not counted twice
    _, rows = v.invariants_table()
    total = rows[-1]
    assert total[1] == 4 and total[2] == 4 * 400 and total[-1] == 0
    assert total[3] > 0                              # allocations happened and were checked
