"""Calibration to the target fill rate (report (4.30), TEST_PLAN "test_calibrate").

The bisection is tested on stub responses with known roots, then on the real model with a short
horizon. Push uses the tuned a, b, g of the default configuration (`forecast/tune.py`).
"""

from dataclasses import replace
from math import ceil, log, log2

import numpy as np
import pytest

from src.config import DEFAULT, CalibrationParams
from src.experiment.calibrate import (CalibrationError, Evaluation, Status, apply_calibrations,
                                      bisect_smallest, build_paths, calibrate, evaluate,
                                      load_calibrations, save_calibrations)

TOL = 1e-3
SHORT = replace(DEFAULT, horizon=replace(DEFAULT.horizon, T=730, T_w=100, beta_target=0.99))


def _stub(beta_of):
    """Response of the stub model: β from a function of θ, Ī = θ."""
    calls = []

    def response(theta):
        calls.append(theta)
        return Evaluation(theta=theta, beta=beta_of(theta), I_mean=theta, results=())
    response.calls = calls
    return response


# 1 ------------------------------------------------------------------------------------------
def test_bisection_finds_the_root_of_a_monotone_response():
    response = _stub(lambda t: 1 - np.exp(-t))                    # β = 0.95 at θ = ln 20
    status, best, trace = bisect_smallest(response, 0.95, 0.0, 8.0, TOL)
    root = log(20)
    assert status is Status.ROOT
    assert root <= best.theta <= root + TOL                      # feasible end of the final bracket
    assert best.beta >= 0.95 and response(best.theta - TOL).beta < 0.95
    assert len(trace) == 2 + ceil(log2(8.0 / TOL))               # lo, hi, then the halvings
    assert [e.theta for e in trace] == response.calls[:len(trace)]


# 2 ------------------------------------------------------------------------------------------
def test_target_met_at_lower_end_and_unreachable_target():
    response = _stub(lambda t: 0.97)
    status, best, trace = bisect_smallest(response, 0.95, 1.0, 4.0, TOL)
    assert status is Status.LOWER_BOUND and best.theta == 1.0 and len(trace) == 1
    with pytest.raises(CalibrationError):
        bisect_smallest(_stub(lambda t: 0.5), 0.95, 0.0, 4.0, TOL)
    with pytest.raises(ValueError):
        bisect_smallest(response, 0.95, 2.0, 2.0, TOL)
    with pytest.raises(ValueError):
        bisect_smallest(response, 0.95, 0.0, 2.0, 0.0)


# 3 ------------------------------------------------------------------------------------------
def test_step_response_lands_in_the_first_feasible_interval():
    status, best, _ = bisect_smallest(_stub(lambda t: 0.96 if t >= 2.0 else 0.90), 0.95, 0.0, 8.0, TOL)
    assert status is Status.ROOT and 2.0 <= best.theta <= 2.0 + TOL
    # noise: not monotone below the root, the result is still feasible
    noisy = _stub(lambda t: 0.96 if (t >= 3.0 or 1.0 < t < 1.2) else 0.90)
    _, best, _ = bisect_smallest(noisy, 0.95, 0.0, 8.0, TOL)
    assert best.beta >= 0.95


# 4 ------------------------------------------------------------------------------------------
def test_push_root_on_the_model():
    paths = build_paths(SHORT, 2)
    cal = calibrate(SHORT, "push", paths=paths)
    assert (cal.policy, cal.parameter, cal.target) == ("push", "k", 0.99)
    lo, hi = SHORT.calibration.k_range
    assert cal.status is Status.ROOT and lo < cal.theta < hi
    # recomputed independently: feasible at θ*, infeasible one tolerance below
    assert evaluate(SHORT, "push", cal.theta, paths).beta >= 0.99
    assert evaluate(SHORT, "push", cal.theta - CalibrationParams().tol, paths).beta < 0.99
    ev = cal.evaluation
    assert ev.beta == pytest.approx(np.mean([r.beta for r in ev.results]), abs=1e-15)
    assert ev.I_mean == pytest.approx(np.mean([r.I_mean for r in ev.results]), abs=1e-9)
    assert len(ev.results) == 2 and ev in cal.trace
    again = calibrate(SHORT, "push", paths=paths)                # deterministic
    assert again.theta == cal.theta and again.evaluation.I_mean == ev.I_mean


def test_default_replications_from_config():
    cfg = replace(SHORT, calibration=replace(SHORT.calibration, n_rep=3))
    cal = calibrate(cfg, "push")
    assert len(cal.evaluation.results) == 3
    assert len(calibrate(cfg, "push", n_rep=1).evaluation.results) == 1


# 5 ------------------------------------------------------------------------------------------
def test_pull_boundary_is_reported():
    cfg = replace(SHORT, pull=replace(SHORT.pull, f=1.0))
    paths = build_paths(cfg, 2)
    beta_lo = evaluate(cfg, "pull", cfg.calibration.f_range[0], paths).beta
    cfg = replace(cfg, horizon=replace(cfg.horizon, beta_target=beta_lo - 0.01))
    cal = calibrate(cfg, "pull", paths=paths)
    assert cal.parameter == "f" and cal.status is Status.LOWER_BOUND
    assert cal.theta == cfg.calibration.f_range[0] == 0.5 and len(cal.trace) == 1


# 6 ------------------------------------------------------------------------------------------
def test_common_random_numbers_across_theta_and_policies():
    paths = build_paths(SHORT, 2)
    snapshot = [{k: getattr(p, k).copy() for k in ("demand", "Lr", "Lc", "init_residual")} for p in paths]
    calibrate(SHORT, "push", paths=paths)
    calibrate(replace(SHORT, pull=replace(SHORT.pull, f=1.0)), "pull", paths=paths)
    for p, s in zip(paths, snapshot):
        assert all(np.array_equal(getattr(p, k), v) for k, v in s.items())
    fresh = build_paths(SHORT, 2)
    assert all(a.equals(b) for a, b in zip(paths, fresh))        # the same replications as a fresh build


# 7 ------------------------------------------------------------------------------------------
def test_validation():
    with pytest.raises(ValueError, match="unknown policy"):
        calibrate(SHORT, "order-mean")
    with pytest.raises(ValueError):
        calibrate(SHORT, "push", lo=2.0, hi=1.0)
    with pytest.raises(ValueError):
        calibrate(SHORT, "push", n_rep=0)
    with pytest.raises(ValueError):
        calibrate(SHORT, "push", paths=[])
    with pytest.raises(ValueError, match="a"):
        calibrate(replace(SHORT, push=replace(SHORT.push, a=None)), "push", n_rep=1)
    with pytest.raises(ValueError):
        CalibrationParams(n_rep=0)
    with pytest.raises(ValueError):
        CalibrationParams(k_range=(1.0, 1.0))
    with pytest.raises(ValueError):
        CalibrationParams(tol=0.0)


# 9 ------------------------------------------------------------------------------------------
def test_saved_calibration_round_trip_and_apply(tmp_path):
    paths = build_paths(SHORT, 2)
    push = calibrate(SHORT, "push", paths=paths)
    cfg = replace(SHORT, horizon=replace(SHORT.horizon, beta_target=SHORT.horizon.beta_target - 0.04))
    pull = calibrate(cfg, "pull", paths=paths)                   # boundary result, still saved
    file = tmp_path / "sub" / "calibration.json"
    save_calibrations([push, pull], file)
    saved = load_calibrations(file)
    assert set(saved) == {"push", "pull"}
    s = saved["push"]
    assert (s.parameter, s.theta, s.status, s.n_rep) == ("k", push.theta, "root", 2)
    assert s.beta == push.evaluation.beta and saved["pull"].parameter == "f"
    applied = apply_calibrations(SHORT, saved)
    assert applied.push.k == push.theta and applied.pull.f == pull.theta
    assert replace(applied, push=replace(applied.push, k=None), pull=replace(applied.pull, f=None)) == SHORT
    only_push = apply_calibrations(SHORT, {"push": saved["push"]})
    assert only_push.push.k == push.theta and only_push.pull.f is None
    file.write_text(file.read_text(encoding="utf-8").replace('"parameter": "k"', '"parameter": "f"'),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="calibrated by"):
        load_calibrations(file)


# 8 ------------------------------------------------------------------------------------------
def test_push_reaches_the_target_at_a_negative_safety_factor():
    """With the tuned a, b, g, β* = 0.95 lies below k = 0 (README, Calibration); the range allows it."""
    cfg = replace(DEFAULT, horizon=replace(DEFAULT.horizon, T=1095, T_w=365))
    cal = calibrate(cfg, "push", n_rep=3)
    assert cfg.horizon.beta_target == 0.95
    assert cal.status is Status.ROOT and cfg.calibration.k_range[0] < cal.theta < 0.0
    assert cal.evaluation.beta >= 0.95
    assert evaluate(cfg, "push", cal.theta - cfg.calibration.tol, build_paths(cfg, 3)).beta < 0.95
