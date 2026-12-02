"""Command line interface: python -m src <command>.

check-inputs   sample check of the input generators
tune-hw        Holt–Winters constants a, b, g (forecast/tune.py)
welch          warm-up length by Welch's procedure (experiment/welch.py)
calibrate      k (push) and f (pull) for β* by bisection (experiment/calibrate.py, (3.16))
run            both policies on common random numbers, criteria with confidence intervals
verify         chapter 5: hand cases, invariants, limit cases, Little's law, monotonicity, n
doe            chapter 6: full factorial 2³ with re-calibration in every point, regression, ANOVA

Machine-readable files in `outputs/` have English headers; the tables meant for the report
(`run_summary.csv`, `calibration_table.csv`, `verify_*.csv`, `doe_7_*.csv`) have Ukrainian headers.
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
DOE_RUNS = "doe_runs.csv"
DOE_FACTORS = "doe_7_1_factors.csv"
DOE_CALIBRATION = "doe_7_2_calibration.csv"
DOE_MATRIX = "doe_7_3_matrix.csv"
DOE_ANOVA = "doe_7_4_anova.csv"
DOE_COEFFICIENTS = "doe_7_5_coefficients.csv"
DOE_JSON = "doe.json"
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
    tables["verify_fig5_1_monotonicity.csv"] = (h, rows)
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
    print(f"replications: n = {n_req} required by (5.1), {n} used; CRN: rho = {crn['rho']:.3f}, "
          f"var(paired) / var(independent) = {crn['var_paired'] / crn['var_independent']:.3f}")
    if summary["mismatches"]:
        print("mismatches in: " + ", ".join(summary["mismatches"]), file=sys.stderr)
        return 1
    return 0


# coded level → Ukrainian sign for the report tables
def _sign(x: int) -> str:
    return "+1" if x > 0 else "−1"


def _fmt(v: float, digits: int = 0) -> str:
    return f"{v:.{digits}f}".replace(".", ",").replace("-", "−")


def doe_cmd(args: argparse.Namespace) -> int:
    from .experiment.calibrate import CalibrationError
    from .experiment.doe import EFFECTS, analyse, design_matrix, response_matrix, run_doe
    from .inputs.leadtime import Lc_moments
    from .plots import plot_interactions
    from .scenarios import spread_tri

    cfg = _config(args)
    if args.reps is not None:
        cfg = replace(cfg, doe=replace(cfg.doe, n_rep=args.reps))
    d = cfg.doe
    try:
        runs = run_doe(cfg, workers=args.workers)
    except CalibrationError as e:
        print(f"doe: {e}", file=sys.stderr)
        return 1
    X = design_matrix()
    a = analyse(X, response_matrix(runs, "I_mean"), alpha=d.alpha)
    out = args.out

    _write_csv(out / DOE_RUNS, ("row", "x1", "x2", "x3", "policy", "spread", "kappa", "parameter", "theta",
                                "rep", "beta", "I_mean", "I_cw", "I_tr", "lost"),
               [[u + 1, *r.x, r.policy, r.spread, r.kappa, r.parameter, f"{r.theta:.4f}", d.rep_offset + j,
                 f"{res.beta:.5f}", f"{res.I_mean:.1f}", f"{res.I_cw:.1f}", f"{res.I_tr:.1f}", res.lost]
                for u, r in enumerate(runs) for j, res in enumerate(r.results)])

    lt = cfg.leadtime
    rows = []
    for x in (-1, 1):
        c = d.sea_spread[0 if x < 0 else 1]
        tri = spread_tri(lt.sea_tri, c)
        _, sd_Lc = Lc_moments(replace(lt, sea_tri=tri))
        rows.append((c, tri, tri.var ** 0.5, sd_Lc))
    _, sd_base = Lc_moments(lt)

    def tri_text(t):
        return f"Tri({_fmt(t.a, 1)}; {_fmt(t.m, 1)}; {_fmt(t.b, 1)})"
    _write_csv(out / DOE_FACTORS, ("Фактор", "Зміст", "Рівень −1", "Рівень +1", "Основний рівень"),
               [["X1", "політика поповнення", "push (R, s, S)", "pull (TOC)", "—"],
                ["X2", "варіативність морського транзиту L_море, діб",
                 f"c = {_fmt(rows[0][0], 1)}: {tri_text(rows[0][1])}, σ = {_fmt(rows[0][2], 2)}, σ(L_c) = {_fmt(rows[0][3], 2)}",
                 f"c = {_fmt(rows[1][0], 1)}: {tri_text(rows[1][1])}, σ = {_fmt(rows[1][2], 2)}, σ(L_c) = {_fmt(rows[1][3], 2)}",
                 f"c = 1: {tri_text(lt.sea_tri)}, σ = {_fmt(lt.sea_tri.var ** 0.5, 2)}, σ(L_c) = {_fmt(sd_base, 2)}"],
                ["X3", "амплітуда сезонності κ", _fmt(d.kappa[0], 1), _fmt(d.kappa[1], 1),
                 _fmt(cfg.demand.kappa, 1)]], encoding="utf-8-sig")

    cal_rows = []
    for u in range(0, len(runs), 2):
        push, pull = runs[u], runs[u + 1]
        cal_rows.append([_sign(push.x[1]), _fmt(push.spread, 1), _sign(push.x[2]), _fmt(push.kappa, 1),
                         _fmt(push.theta, 3), _fmt(push.beta_cal, 4), _fmt(push.values("beta").mean(), 4),
                         _fmt(pull.theta, 3), _fmt(pull.beta_cal, 4), _fmt(pull.values("beta").mean(), 4)])
    _write_csv(out / DOE_CALIBRATION, ("x2", "c", "x3", "κ", "k*", "β push (калібр.)", "β push (оцінка)",
                                       "f*", "β pull (калібр.)", "β pull (оцінка)"), cal_rows,
               encoding="utf-8-sig")

    Z = a.Z
    _write_csv(out / DOE_MATRIX, ("№", "x1", "x2", "x3", "x1x2", "x1x3", "x2x3", "x1x2x3", "ȳ, од.", "s², од.²",
                                  "ŷ, од.", "Ī ЦС, од.", "Ī_tr, од."),
               [[u + 1, *(_sign(int(v)) for v in Z[u, 1:]), _fmt(a.mean[u]), _fmt(a.var[u]), _fmt(a.y_hat[u]),
                 _fmt(runs[u].values("I_cw").mean()), _fmt(runs[u].values("I_tr").mean())]
                for u in range(a.N)], encoding="utf-8-sig")
    _write_csv(out / DOE_COEFFICIENTS, ("Коефіцієнт", "Значення, од.", "t", "Значущий"),
               [[EFFECTS[j], _fmt(a.b[j], 1), _fmt(a.t[j], 2), "так" if a.significant[j] else "ні"]
                for j in range(len(EFFECTS))], encoding="utf-8-sig")
    source = {"error": "похибка", "total": "разом"}
    _write_csv(out / DOE_ANOVA, ("Джерело", "SS", "df", "MS", "F", "p", "Частка SS, %"),
               [[source.get(r.source, r.source.replace("b", "X", 1) if len(r.source) == 2 else
                  "×".join(f"X{c}" for c in r.source[1:])),
                 f"{r.SS:.4g}", r.df, "" if r.MS != r.MS else f"{r.MS:.4g}",
                 "" if r.F != r.F else _fmt(r.F, 2), "" if r.p != r.p else f"{r.p:.2g}", _fmt(100 * r.share, 2)]
                for r in a.anova], encoding="utf-8-sig")

    diff = {f"{x2},{x3}": a.policy_difference(x2, x3) for x2 in (-1, 1) for x3 in (-1, 1)}
    summary = {"n_rep": a.n, "N": a.N, "alpha": a.alpha, "rep_offset": d.rep_offset,
               "cochran": {"G": a.G, "G_crit": a.G_crit, "homogeneous": a.homogeneous},
               "s2_y": a.s2_y, "s_b": a.s_b, "t_crit": a.t_crit,
               "coefficients": {EFFECTS[j]: {"b": float(a.b[j]), "t": float(a.t[j]),
                                             "significant": bool(a.significant[j])} for j in range(len(EFFECTS))},
               "fisher": {"df_ad": a.df_ad, "s2_ad": a.s2_ad, "F": a.F, "F_crit": a.F_crit, "adequate": a.adequate},
               "pull_minus_push": diff,
               "points": [{"x": list(r.x), "policy": r.policy, "theta": r.theta, "status": r.status,
                           "beta_cal": r.beta_cal, "beta": float(r.values("beta").mean()),
                           "I_mean": float(r.values("I_mean").mean())} for r in runs]}
    (out / DOE_JSON).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    fig = plot_interactions(runs, a, args.figures)

    for r, ybar in zip(runs, a.mean):
        print(f"x = {r.x!s:<12} {r.policy:<4} {r.parameter}* = {r.theta:7.4f}  beta = "
              f"{r.values('beta').mean():.4f}  I = {ybar:9.0f}")
    print(f"Cochran G = {a.G:.3f} (crit {a.G_crit:.3f}); "
          + "  ".join(f"{EFFECTS[j]} = {a.b[j]:.1f}{'*' if a.significant[j] else ''}" for j in range(8)))
    fisher = "not applicable" if a.adequate is None else f"F = {a.F:.2f} (crit {a.F_crit:.2f})"
    print(f"Fisher: {fisher}; pull − push: " + ", ".join(f"({k}) {v:,.0f}" for k, v in diff.items()))
    print(f"-> {out}/doe_*.csv, {out / DOE_JSON}, {fig}")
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
                       help="chapter 5 tables and figure 5.1 -> outputs/verify_*.csv, figures/fig5_1_monotonicity.png")
    p.add_argument("--n", type=int, default=None,
                   help="replications for the confidence intervals (default: n required by (5.1))")
    p.add_argument("--calibration", type=Path, default=None,
                   help=f"calibration file (default: <out>/{CALIBRATION_JSON})")
    p.set_defaults(func=verify_cmd)

    p = sub.add_parser("doe", parents=[common, horizon],
                       help="chapter 6: 2^3 factorial design, regression, ANOVA -> outputs/doe_*.csv, "
                            "figures/fig6_1_interactions.png (--reps = replications per point)")
    p.set_defaults(func=doe_cmd)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    code = args.func(args)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
