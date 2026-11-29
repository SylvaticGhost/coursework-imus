"""Command line interface and report figures (TEST_PLAN "test_cli", "test_plots").

One short chain (tune-hw → welch → calibrate → run --trace → figures) runs once for the module; the
tests then look at the files it wrote.
"""

import csv
import json

import numpy as np
import pytest

from src.cli import main
from src.config import DEFAULT
from src.experiment.calibrate import load_calibrations
from src.plots import make_figures, plot_calibration, plot_dbm, plot_run, plot_welch, read_columns

SHORT = ["--T", "730", "--T-w", "100"]


def _call(argv):
    try:
        main(argv)
    except SystemExit as e:
        return e.code
    return 0


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    out = tmp_path_factory.mktemp("outputs")
    figures = tmp_path_factory.mktemp("figures")
    base = ["--out", str(out), "--figures", str(figures)]
    codes = {
        "tune": _call(["tune-hw", *base, "--reps", "1", *SHORT]),
        "welch": _call(["welch", *base, "--reps", "2", *SHORT]),
        "calibrate": _call(["calibrate", *base, "--policy", "push", "--reps", "2", *SHORT]),
        "run": _call(["run", *base, "--reps", "2", "--f", "1.2", "--trace", *SHORT]),
    }
    return out, figures, codes


# 1 ------------------------------------------------------------------------------------------
def test_tune_hw_writes_the_constants(chain):
    out, _, codes = chain
    assert codes["tune"] == 0
    row = json.loads((out / "tune_hw.json").read_text(encoding="utf-8"))
    assert all(0 < row[k] < 1 for k in ("a", "b", "g")) and row["mse"] > 0 and row["n_series"] == 4


# 2 ------------------------------------------------------------------------------------------
def test_welch_files(chain):
    out, _, codes = chain
    assert codes["welch"] in (0, 1)                              # 1 = a policy did not settle (reported, not an error)
    info = json.loads((out / "welch.json").read_text(encoding="utf-8"))
    assert set(info["policies"]) == {"push", "pull"} and info["n_rep"] == 2
    assert info["T_w_config"] == 100                             # the configured warm-up is never changed
    cols = read_columns(out / "welch.csv")
    assert len(cols["day"]) == 730
    assert np.isnan(cols["smoothed_push"][-1]) and not np.isnan(cols["smoothed_push"][0])
    assert codes["welch"] == (0 if info["T_w_suggested"] is not None else 1)


# 3 ------------------------------------------------------------------------------------------
def test_calibrate_files_and_run_uses_the_saved_theta(chain):
    out, _, codes = chain
    assert codes["calibrate"] == 0 and codes["run"] == 0
    saved = load_calibrations(out / "calibration.json")
    assert set(saved) == {"push"} and saved["push"].parameter == "k" and saved["push"].n_rep == 2
    with (out / "calibration_trace.csv").open(encoding="utf-8") as f:
        trace = list(csv.DictReader(f))
    assert trace[0]["step"] == "0" and {r["policy"] for r in trace} == {"push"}
    with (out / "calibration_table.csv").open(encoding="utf-8-sig") as f:
        table = list(csv.reader(f))
    assert table[0][:3] == ["Політика", "Параметр", "θ*"] and table[1][0] == "push"
    with (out / "run_summary.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "Політика" and {r[0] for r in rows[1:]} == {"push", "pull"}
    push_theta = {r[1] for r in rows[1:] if r[0] == "push"}
    assert push_theta == {f"{saved['push'].theta:.4f}"}          # θ taken from calibration.json
    assert {r[1] for r in rows[1:] if r[0] == "pull"} == {"1.2000"}   # --f given on the command line


def test_run_reports_confidence_intervals(chain):
    out, _, _ = chain
    with (out / "run_summary.csv").open(encoding="utf-8-sig") as f:
        rows = {(r[0], r[2]): r for r in csv.reader(f)}
    beta = rows[("push", "β, рівень доступності")]
    assert 0.5 < float(beta[3]) <= 1.0 and float(beta[5]) >= 0 and beta[6] == "2"
    assert ("pull", "β регіону 4") in rows


# 4 ------------------------------------------------------------------------------------------
def test_trace_files_and_figures(chain):
    out, figures, _ = chain
    for p in ("push", "pull"):
        cols = read_columns(out / f"daily_state_{p}.csv")
        assert len(cols["day"]) == 730 and "on_hand_cw" in cols
    assert "B_cw" in read_columns(out / "daily_state_pull.csv")
    files = make_figures(out, figures, 100, DEFAULT.welch.half_window, DEFAULT.horizon.beta_target)
    names = {f.name for f in files}
    assert {"welch.png", "calibration_push.png", "run_trajectories.png", "dbm_buffers.png"} <= names
    assert all(f.stat().st_size > 1000 for f in files)


# 5 ------------------------------------------------------------------------------------------
def test_run_without_a_parameter_fails_clearly(tmp_path, capsys):
    code = _call(["run", "--out", str(tmp_path), "--policy", "pull", "--reps", "1", *SHORT])
    assert code == 2
    assert "run `calibrate` first" in capsys.readouterr().err
    assert not (tmp_path / "run_summary.csv").exists()


def test_invalid_horizon_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        main(["run", "--out", str(tmp_path), "--T", "100", "--T-w", "200"])
    with pytest.raises(SystemExit):
        main(["run", "--policy", "order-mean"])                  # argparse rejects an unknown policy


# 6 ------------------------------------------------------------------------------------------
def test_figures_from_synthetic_data(tmp_path):
    day = np.arange(500.0)
    series = {"push": (20000 - day, 19000 - day[:400]), "pull": (day * 100, day[:400] * 100)}
    welch_files = plot_welch(series, {"push": 70, "pull": None}, tmp_path, 100, 50)
    cal = {"push": [(-1.5, 0.9, 1.0e4), (6.0, 1.0, 5.0e4), (2.25, 0.99, 3.0e4)]}
    cal_files = plot_calibration(cal, 0.95, tmp_path)
    cols = {"on_hand_cw": day, "in_transit_cw": day, "on_hand_r0": day, "in_transit_r0": day,
            "B_cw": day + 5, "B_r0": day + 5}
    run_files = plot_run({"push": cols, "pull": cols}, 100, tmp_path)
    dbm_files = plot_dbm(cols, tmp_path)
    for f in (*welch_files, *cal_files, *run_files, *dbm_files):
        assert f.exists() and f.stat().st_size > 1000
