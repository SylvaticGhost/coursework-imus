"""Command line interface: python -m invsim <command>.

Only `check-inputs` exists so far; run, welch, tune-hw, calibrate and doe come with later steps.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from invsim.config import DEFAULT

OUTPUTS = Path("outputs")
FIGURES = Path("figures")
CHECK_CSV = "inputs_check.csv"
CHECK_HEADER = ("Величина", "Розподіл", "E теор.", "σ теор.", "E емп.", "σ емп.",
                "Критерій", "p-значення")


def check_inputs_cmd(args: argparse.Namespace) -> None:
    from invsim.inputs.check import check_inputs
    from invsim.plots import plot_input_checks

    cfg = DEFAULT
    rows = check_inputs(cfg, rep=args.rep)
    OUTPUTS.mkdir(exist_ok=True)
    out = OUTPUTS / CHECK_CSV
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(CHECK_HEADER)
        for r in rows:
            p = "" if r.pvalue != r.pvalue else f"{r.pvalue:.4f}"
            w.writerow([r.name, r.law, f"{r.mean_th:.3f}", f"{r.sd_th:.3f}",
                        f"{r.mean_emp:.3f}", f"{r.sd_emp:.3f}", r.test, p])
    figs = plot_input_checks(rows, FIGURES, cfg.check.hist_bins)
    print(f"{out}: {len(rows)} rows; {len(figs)} figures in {FIGURES}/")
    for r in rows:
        p = "-" if r.pvalue != r.pvalue else f"{r.pvalue:.4f}"
        print(f"  {r.name:<18} E {r.mean_th:9.3f} / {r.mean_emp:9.3f}   "
              f"sd {r.sd_th:8.3f} / {r.sd_emp:8.3f}   {r.test:<3} p = {p}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="invsim")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check-inputs", help="sample check of input generators -> "
                       f"{OUTPUTS}/{CHECK_CSV} and {FIGURES}/")
    p.add_argument("--rep", type=int, default=0, help="replication number of the streams")
    p.set_defaults(func=check_inputs_cmd)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
