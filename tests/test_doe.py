"""Factorial experiment 2³ of chapter 6 (TEST_PLAN "test_doe").

Factor levels and the design are checked directly; the statistical processing on synthetic data with
known effects; the full pipeline on the model with a short horizon and few replications.
"""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT, DoeParams
from src.experiment.doe import (EFFECTS, analyse, cochran_critical, design_matrix, effect_columns,
                                response_matrix, run_doe)
from src.inputs.leadtime import Lc_moments
from src.scenarios import factor_values, scenario, spread_tri


def test_spread_keeps_the_mean_and_scales_the_sd():
    base = DEFAULT.leadtime.sea_tri
    for c in (0.5, 1.0, 1.5):
        t = spread_tri(base, c)
        assert t.mean == pytest.approx(base.mean)
        assert t.var ** 0.5 == pytest.approx(c * base.var ** 0.5)
    same = spread_tri(base, 1.0)
    assert (same.a, same.m, same.b) == pytest.approx((base.a, base.m, base.b))
    with pytest.raises(ValueError):
        spread_tri(base, 0.0)


def test_scenario_changes_only_x2_and_x3():
    d = DEFAULT.doe
    for x2 in (-1, 1):
        for x3 in (-1, 1):
            cfg = scenario(DEFAULT, x2, x3)
            c, kappa = factor_values(DEFAULT, x2, x3)
            assert c == d.sea_spread[(x2 + 1) // 2] and kappa == d.kappa[(x3 + 1) // 2]
            assert cfg.demand.kappa == kappa
            assert cfg.leadtime.mean_L_c == pytest.approx(DEFAULT.leadtime.mean_L_c)
            assert Lc_moments(cfg.leadtime)[1] != pytest.approx(Lc_moments(DEFAULT.leadtime)[1])
            assert replace(cfg, leadtime=DEFAULT.leadtime, demand=DEFAULT.demand) == DEFAULT
    with pytest.raises(ValueError):
        scenario(DEFAULT, 0, 1)
    with pytest.raises(ValueError):
        DoeParams(sea_spread=(1.5, 0.5))
    with pytest.raises(ValueError):
        DoeParams(n_rep=1)


def test_design_is_full_orthogonal_and_in_yates_order():
    X = design_matrix()
    assert X.shape == (8, 3)
    assert [tuple(r) for r in X[:4]] == [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1)]
    assert len({tuple(r) for r in X}) == 8
    Z = effect_columns(X)
    assert np.array_equal(Z.T @ Z, 8 * np.eye(8))


def _synthetic(b_true, n=10, sd=1.0, seed=7):
    X = design_matrix()
    Z = effect_columns(X)
    rng = np.random.default_rng(seed)
    y = (Z @ np.asarray(b_true))[:, None] + rng.normal(0.0, sd, size=(8, n))
    return X, y


def test_analysis_recovers_known_effects_and_is_consistent():
    b_true = [100.0, -20.0, 8.0, 6.0, 0.0, 5.0, 0.0, 0.0]
    X, y = _synthetic(b_true)
    a = analyse(X, y)
    assert np.allclose(a.b, b_true, atol=5 * a.s_b)
    assert list(a.significant) == [True, True, True, True, False, True, False, False]
    assert a.df_ad == 3 and a.adequate is True and a.homogeneous
    # ANOVA ↔ regression: SS_j = N n b_j², F_j = t_j², and the sums of squares add up
    rows = {r.source: r for r in a.anova}
    for j, name in enumerate(EFFECTS[1:], start=1):
        assert rows[name].SS == pytest.approx(a.N * a.n * a.b[j] ** 2)
        assert rows[name].F == pytest.approx(a.t[j] ** 2)
    assert sum(r.SS for r in a.anova if r.source != "total") == pytest.approx(rows["total"].SS)
    # Δ(pull − push) of the reduced model
    assert a.policy_difference(1, -1) == pytest.approx(2 * (a.b[1] - a.b[5]))


def test_cochran_critical_value_and_heterogeneous_variances():
    assert cochran_critical(0.05, 4, 2) == pytest.approx(0.7679, abs=2e-3)      # Cochran's table
    X, y = _synthetic([0.0] * 8)
    y[0] *= 10.0
    assert not analyse(X, y).homogeneous


def test_saturated_model_reports_fisher_as_not_applicable():
    X, y = _synthetic([50.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0], sd=0.1)
    a = analyse(X, y)
    assert a.significant.all() and a.df_ad == 0 and a.adequate is None
    with pytest.raises(ValueError):
        analyse(X, y[:, :1])


def test_doe_on_the_model_short_horizon():
    cfg = replace(DEFAULT, horizon=replace(DEFAULT.horizon, T=1095),
                  doe=replace(DEFAULT.doe, n_rep=2))
    runs = run_doe(cfg)
    assert [r.x for r in runs] == [tuple(int(v) for v in row) for row in design_matrix()]
    assert [r.policy for r in runs] == ["push", "pull"] * 4
    for r in runs:
        assert r.status == "root" and r.beta_cal >= cfg.horizon.beta_target
        assert len(r.results) == 2
    # common random numbers: within an (X2, X3) point both policies see the same demand
    for u in range(0, 8, 2):
        assert [res.demand for res in runs[u].results] == [res.demand for res in runs[u + 1].results]
    y = response_matrix(runs)
    assert y.shape == (8, 2)
    a = analyse(design_matrix(), y)
    assert a.b[1] < 0                 # pull holds less stock at equal β
    assert run_doe(cfg, workers=2)[3].theta == runs[3].theta


def test_doe_command_writes_the_report_tables(tmp_path):
    from src.cli import main

    out, figs = tmp_path / "out", tmp_path / "fig"
    main(["doe", "--out", str(out), "--figures", str(figs), "--T", "1095", "--reps", "2"])
    for name in ("doe_runs.csv", "doe_7_1_factors.csv", "doe_7_2_calibration.csv", "doe_7_3_matrix.csv",
                 "doe_7_4_anova.csv", "doe_7_5_coefficients.csv", "doe.json"):
        assert (out / name).stat().st_size > 0
    assert (figs / "fig6_1_interactions.png").exists()
    lines = (out / "doe_runs.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 8 * 2
