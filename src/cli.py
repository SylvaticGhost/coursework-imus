"""Command line interface: python -m src <command>.

check-inputs   sample check of the input generators
tune-hw        Holt–Winters constants a, b, g (forecast/tune.py)
welch          warm-up length by Welch's procedure (experiment/welch.py)
calibrate      k (push) and f (pull) for β* by bisection (experiment/calibrate.py, (4.33))
run            both policies on common random numbers, criteria with confidence intervals
verify         chapter 6: hand cases, invariants, limit cases, Little's law, monotonicity, n

Machine-readable files in `outputs/` have English headers; the tables meant for the report
(`run_summary.csv`, `calibration_table.csv`) have Ukrainian headers. `doe` comes with chapter 7.
Exit codes: 0 ok, 1 a policy did not settle (`welch`) or could not be calibrated, 2 a parameter is missing (`run`).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import DEFAULT, Config

OUTPUTS = Path("outputs")
FIGURES = Path("figures")
CHECK_CSV = "inputs_check.csv"
CHECK_HEADER = ("Величина", "Розподіл", "E теор.", "σ теор.", "E емп.", "σ емп.",
                "Критерій", "p-значення")
CALIBRATION_JSON = "calibration.json"
CALIBRATION_TRACE = "calibration_trace.csv"
CALIBRATION_TABLE = "calibration_table.csv"
WELCH_CSV = "welch.csv"
WELCH_JSON = "welch.json"
TUNE_JSON = "tune_hw.json"
RUN_SUMMARY = "run_summary.csv"
DAILY_STATE = "daily_state_{policy}.csv"
POLICY_NAMES = ("push", "pull")


# -- helpers ---------------------------------------------------------------------------------------
def _config(args: argparse.Namespace) -> Config:
    """DEFAULT with the horizon overridden by --T / --T-w (short runs for tests and smoke checks)."""
    cfg = DEFAULT
    h = cfg.horizon
    T = h.T if args.T is None else args.T
    T_w = h.T_w if args.T_w is None else args.T_w
    if (T, T_w) != (h.T, h.T_w):
        cfg = replace(cfg, horizon=replace(h, T=T, T_w=T_w))
    return cfg


def _write_csv(path: Path, header, rows, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding=encoding) as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _policies(arg: str) -> tuple[str, ...]:
    return POLICY_NAMES if arg == "both" else (arg,)


# -- commands --------------------------------------------------------------------------------------
def check_inputs_cmd(args: argparse.Namespace) -> int:
    from .inputs.check import check_inputs
    from .plots import plot_input_checks

    cfg = DEFAULT
    rows = check_inputs(cfg, rep=args.rep)
    out = args.out / CHECK_CSV
    _write_csv(out, CHECK_HEADER,
               [[r.name, r.law, f"{r.mean_th:.3f}", f"{r.sd_th:.3f}", f"{r.mean_emp:.3f}",
                 f"{r.sd_emp:.3f}", r.test, "" if r.pvalue != r.pvalue else f"{r.pvalue:.4f}"]
                for r in rows], encoding="utf-8-sig")
    figs = plot_input_checks(rows, args.figures, cfg.check.hist_bins)
    print(f"{out}: {len(rows)} rows; {len(figs)} figures in {args.figures}/")
    for r in rows:
        p = "-" if r.pvalue != r.pvalue else f"{r.pvalue:.4f}"
        print(f"  {r.name:<18} E {r.mean_th:9.3f} / {r.mean_emp:9.3f}   "
              f"sd {r.sd_th:8.3f} / {r.sd_emp:8.3f}   {r.test:<3} p = {p}")
    return 0


def tune_hw_cmd(args: argparse.Namespace) -> int:
    from .forecast.tune import tune_hw

    cfg = _config(args)
    if args.reps is not None:
        cfg = replace(cfg, tune=replace(cfg.tune, n_rep=args.reps))
    res = tune_hw(cfg)
    row = {"a": res.a, "b": res.b, "g": res.g, "mse": res.mse, "n_series": res.n_series,
           "n_weeks": res.n_weeks, "n_evals": res.n_evals, "at_bound": list(res.at_bound)}
    path = args.out / TUNE_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"a = {res.a:.4f}  b = {res.b:.4f}  g = {res.g:.4f}   MSE = {res.mse:.1f}  "
          f"({res.n_series} series x {res.n_weeks} weeks, {res.n_evals} evaluations)")
    if res.at_bound:
        print(f"on the bound: {', '.join(res.at_bound)}")
    print(f"-> {path}; copy a, b, g to PushParams in config.py if they differ from the defaults")
    return 0


def welch_cmd(args: argparse.Namespace) -> int:
    from .experiment.welch import Settling, recommended_warmup, welch

    cfg = _config(args)
    if args.reps is not None:
        cfg = replace(cfg, welch=replace(cfg.welch, n_rep=args.reps))
    results = welch(cfg, workers=args.workers)
    T = cfg.horizon.T
    header = ["day"]
    cols = []
    for r in results:
        header += [f"mean_{r.policy}", f"smoothed_{r.policy}"]
        smoothed = np.full(T, np.nan)
        smoothed[:len(r.smoothed)] = r.smoothed
        cols += [r.mean_series, smoothed]
    _write_csv(args.out / WELCH_CSV, header,
               [[d, *("" if c[d] != c[d] else f"{c[d]:.3f}" for c in cols)] for d in range(T)])
    suggestion = recommended_warmup(results)
    summary = {"n_rep": cfg.welch.n_rep, "half_window": cfg.welch.half_window, "tol": cfg.welch.tol,
               "T_w_config": cfg.horizon.T_w, "T_w_suggested": suggestion,
               "policies": {r.policy: {"theta": r.theta, "status": r.settling.value,
                                       "settle_day": r.settle_day, "level": r.level} for r in results}}
    (args.out / WELCH_JSON).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for r in results:
        day = "-" if r.settle_day is None else r.settle_day
        print(f"{r.policy:<5} theta = {r.theta:g}  {r.settling.value:<11} warm-up day {day}  "
              f"level {r.level:,.0f}")
    if suggestion is None:
        print("suggested T_w: none (a policy did not settle)")
    else:
        print(f"suggested T_w = {suggestion} days (configured T_w = {cfg.horizon.T_w}; not changed)")
    if any(r.settling is Settling.NOT_SETTLED for r in results):
        return 1
    return 0


def calibrate_cmd(args: argparse.Namespace) -> int:
    from .experiment.calibrate import (CalibrationError, build_paths, calibrate, save_calibrations)

    cfg = _config(args)
    n = cfg.calibration.n_rep if args.reps is None else args.reps
    paths = build_paths(cfg, n)                          # one set of trajectories for both policies (CRN)
    done, failed, trace_rows = [], False, []
    for name in _policies(args.policy):
        try:
            cal = calibrate(cfg, name, paths=paths)
        except CalibrationError as e:
            print(f"{name}: {e}", file=sys.stderr)
            failed = True
            continue
        done.append(cal)
        ev = cal.evaluation
        print(f"{name}: {cal.parameter}* = {cal.theta:.4f}  [{cal.status.value}]  "
              f"beta = {ev.beta:.4f}  I = {ev.I_mean:,.0f}  ({len(cal.trace)} evaluations, {n} replications)")
        trace_rows += [[name, cal.parameter, step, e.theta, e.beta, e.I_mean]
                       for step, e in enumerate(cal.trace)]
    if done:
        save_calibrations(done, args.out / CALIBRATION_JSON)
        _write_csv(args.out / CALIBRATION_TRACE, ("policy", "parameter", "step", "theta", "beta", "I_mean"),
                   trace_rows)
        _write_csv(args.out / CALIBRATION_TABLE,
                   ("Політика", "Параметр", "θ*", "Статус", "β*", "β(θ*)", "Ī(θ*)", "n"),
                   [[c.policy, c.parameter, f"{c.theta:.4f}", c.status.value, f"{c.target:.2f}",
                     f"{c.evaluation.beta:.4f}", f"{c.evaluation.I_mean:.0f}", len(c.evaluation.results)]
                    for c in done], encoding="utf-8-sig")
        print(f"-> {args.out / CALIBRATION_JSON}")
    return 1 if failed else 0


# metric name, Ukrainian label, function of a Result
def _metrics(n_regions: int):
    rows = [("beta", "β, рівень доступності", "beta"),
            ("I_mean", "Ī, запас у наявності, од.", "I_mean"),
            ("I_cw", "Ī ЦС, од.", "I_cw"),
            ("I_tr", "Ī_tr, запас у дорозі, од.", "I_tr"),
            ("lost", "втрачений попит, од.", "lost"),
            ("n_orders_cw", "замовлень ЦС", "n_orders_cw")]
    for i in range(n_regions):
        rows.append((f"beta_r{i + 1}", f"β регіону {i + 1}", lambda r, i=i: r.beta_region[i]))
        rows.append((f"I_r{i + 1}", f"Ī регіону {i + 1}, од.", lambda r, i=i: r.I_region[i]))
    return rows


def run_cmd(args: argparse.Namespace) -> int:
    from .experiment.calibrate import apply_calibrations, load_calibrations
    from .experiment.policies import make_policy, with_theta
    from .experiment.replications import run_replications
    from .run import simulate
    from .stats.recorder import Recorder

    cfg = _config(args)
    saved_path = args.calibration or args.out / CALIBRATION_JSON
    if saved_path.exists():
        cfg = apply_calibrations(cfg, load_calibrations(saved_path))
    for name, theta in (("push", args.k), ("pull", args.f)):
        if theta is not None:
            cfg = with_theta(cfg, name, theta)
    n = cfg.calibration.n_rep if args.reps is None else args.reps
    rows = []
    for name in _policies(args.policy):
        try:
            make_policy(cfg, name)
        except ValueError as e:
            print(f"{name}: {e}; run `calibrate` first or pass --k / --f", file=sys.stderr)
            return 2
        theta = cfg.push.k if name == "push" else cfg.pull.f
        sample = run_replications(cfg, name, n, workers=args.workers)
        print(f"{name} (theta = {theta:.4f}, {n} replications)")
        for key, label, metric in _metrics(cfg.N):
            s = sample.summary(metric)
            rows.append([name, f"{theta:.4f}", label, f"{s.mean:.4f}", f"{s.sd:.4f}",
                         f"{s.half_width:.4f}", s.n])
            if key in ("beta", "I_mean", "I_tr", "lost"):
                print(f"  {key:<7} {s.mean:12.4f} ± {s.half_width:.4f}")
        if args.trace:
            rec = Recorder(cfg.horizon.T, cfg.N)
            simulate(cfg, make_policy(cfg, name), rep=0, recorder=rec)
            rec.to_csv(args.out / DAILY_STATE.format(policy=name))
    _write_csv(args.out / RUN_SUMMARY, ("Політика", "θ", "Показник", "Середнє", "σ",
                                        "Півширина ДІ 95 %", "n"), rows, encoding="utf-8-sig")
    print(f"-> {args.out / RUN_SUMMARY}")
    return 0


def verify_cmd(args: argparse.Namespace) -> int:
    from .experiment.calibrate import apply_calibrations, load_calibrations
    from .experiment.verify import Verifier
    from .plots import plot_monotonicity

    cfg = _config(args)
    saved_path = args.calibration or args.out / CALIBRATION_JSON
    if not saved_path.exists():
        print(f"{saved_path} not found: run `calibrate` first", file=sys.stderr)
        return 2
    cfg = apply_calibrations(cfg, load_calibrations(saved_path))
    if args.reps is not None:
        cfg = replace(cfg, verify=replace(cfg.verify, n0=args.reps))
    v = Verifier(cfg, workers=args.workers)
    out = args.out
    tables = {}
    tables["verify_6_2_trajectory.csv"] = v.deterministic_table()
    tables["verify_6_2_criteria.csv"] = v.criteria_table()
    tables["verify_6_3_rules.csv"] = v.rules_table()
    tables["verify_6_4_mutations.csv"] = v.mutation_table()
    tables["verify_6_6_limits.csv"] = v.limits_table()
    h, rows, E_ceil = v.little_table()
    tables["verify_6_7_little.csv"] = (h, rows)
    h, rows, data = v.monotonicity()
    tables["verify_fig6_2_monotonicity.csv"] = (h, rows)
    h, rows, n_req, crn = v.replications_table()
    tables["verify_6_8_replications.csv"] = (h, rows)
    n = max(n_req, cfg.verify.n0) if args.n is None else args.n
    tables["verify_6_9_intervals.csv"] = v.intervals_table(n)
    tables["verify_6_5_invariants.csv"] = v.invariants_table()
    for name, (header, rows) in tables.items():
        _write_csv(out / name, header, rows, encoding="utf-8-sig")
    fig = plot_monotonicity(data, args.figures)
    summary = {"n_required": n_req, "n_used": n, "E_ceil_Lc": E_ceil, "crn": crn,
               "theta": {"push": cfg.push.k, "pull": cfg.pull.f},
               "mismatches": [name for name, (_, rows) in tables.items()
                              if any(row and row[-1] == "НІ" for row in rows)]}
    (out / "verify.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(tables)} tables in {out}/verify_*.csv, figure {fig}")
    print(f"replications: n = {n_req} required by (6.2), {n} used; CRN: rho = {crn['rho']:.3f}, "
          f"var(paired) / var(independent) = {crn['var_paired'] / crn['var_independent']:.3f}")
    if summary["mismatches"]:
        print("mismatches in: " + ", ".join(summary["mismatches"]), file=sys.stderr)
        return 1
    return 0


# -- parser ----------------------------------------------------------------------------------------
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=OUTPUTS, help="directory for data files")
    common.add_argument("--figures", type=Path, default=FIGURES, help="directory for figures")
    horizon = argparse.ArgumentParser(add_help=False)
    horizon.add_argument("--T", type=int, default=None, help="horizon in days (default: from config)")
    horizon.add_argument("--T-w", dest="T_w", type=int, default=None,
                         help="warm-up in days (default: from config)")
    horizon.add_argument("--reps", type=int, default=None, help="number of replications")
    horizon.add_argument("--workers", type=int, default=1, help="worker processes for replications")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check-inputs", parents=[common], help="sample check of input generators -> "
                       f"{OUTPUTS}/{CHECK_CSV} and {FIGURES}/")
    p.add_argument("--rep", type=int, default=0, help="replication number of the streams")
    p.set_defaults(func=check_inputs_cmd)

    p = sub.add_parser("tune-hw", parents=[common, horizon],
                       help="Holt-Winters a, b, g on pilot replications -> outputs/tune_hw.json")
    p.set_defaults(func=tune_hw_cmd)

    p = sub.add_parser("welch", parents=[common, horizon],
                       help="warm-up length by Welch's procedure -> outputs/welch.csv, welch.json")
    p.set_defaults(func=welch_cmd)

    p = sub.add_parser("calibrate", parents=[common, horizon],
                       help="k (push) and f (pull) for beta* by bisection -> outputs/calibration.json")
    p.add_argument("--policy", choices=(*POLICY_NAMES, "both"), default="both")
    p.set_defaults(func=calibrate_cmd)

    p = sub.add_parser("run", parents=[common, horizon],
                       help="replications of both policies on common random numbers -> outputs/run_summary.csv")
    p.add_argument("--policy", choices=(*POLICY_NAMES, "both"), default="both")
    p.add_argument("--k", type=float, default=None, help="push safety factor (default: calibrated)")
    p.add_argument("--f", type=float, default=None, help="pull buffer factor (default: calibrated)")
    p.add_argument("--calibration", type=Path, default=None,
                   help=f"calibration file (default: <out>/{CALIBRATION_JSON})")
    p.add_argument("--trace", action="store_true", help="also write the daily state of replication 0")
    p.set_defaults(func=run_cmd)

    p = sub.add_parser("verify", parents=[common, horizon],
                       help="chapter 6 tables and figure 6.2 -> outputs/verify_*.csv, figures/fig6_2_monotonicity.png")
    p.add_argument("--n", type=int, default=None,
                   help="replications for the confidence intervals (default: n required by (6.2))")
    p.add_argument("--calibration", type=Path, default=None,
                   help=f"calibration file (default: <out>/{CALIBRATION_JSON})")
    p.set_defaults(func=verify_cmd)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    code = args.func(args)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
