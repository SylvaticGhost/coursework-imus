"""Report figures (titles, axis labels and legends in Ukrainian)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"

HIST_COLOR = "#8FB3D9"
THEORY_COLOR = "#C2410C"
FIG_SIZE = (6.0, 3.6)
DPI = 200


def _slug(name: str) -> str:
    keep = [ch if ch.isalnum() else "_" for ch in name.split(" ")[0]]
    return "".join(keep).strip("_")


def plot_input_checks(rows, outdir: Path, bins: int) -> list[Path]:
    """One histogram per checked input with its theoretical density / pmf (chapter 5)."""
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in rows:
        fig, ax = plt.subplots(figsize=FIG_SIZE)
        x = row.sample
        discrete = np.issubdtype(x.dtype, np.integer)
        if discrete and x.max() - x.min() < bins:
            values, counts = np.unique(x, return_counts=True)
            ax.bar(values, counts / len(x), width=0.6, color=HIST_COLOR, label="вибірка")
            if row.dist is not None:
                ax.plot(values, row.dist.pmf(values), "o", color=THEORY_COLOR, label="теорія")
            ax.set_xticks(values)
            ax.set_ylabel("частка")
        else:
            ax.hist(x, bins=bins, density=True, color=HIST_COLOR, edgecolor="white",
                    linewidth=0.5, label="вибірка")
            grid = np.linspace(x.min(), x.max(), 400)
            if row.dist is not None:
                y = row.dist.pmf(np.round(grid)) if discrete else row.dist.pdf(grid)
                ax.plot(grid, y, color=THEORY_COLOR, linewidth=2, label="теорія")
            ax.set_ylabel("щільність")
        p_text = "" if np.isnan(row.pvalue) else f", p = {row.pvalue:.3f}"
        ax.set_title(f"{row.name}: {row.law}{p_text}", fontsize=10)
        ax.set_xlabel("значення")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        path = outdir / f"inputs_{_slug(row.name)}.png"
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        paths.append(path)
    return paths


# -- chapter 4: warm-up, calibration, trajectories ------------------------------------------------
POLICY_LABEL = {"push": "Push (R, s, S)", "pull": "Pull (TOC)"}
POLICY_COLOR = {"push": HIST_COLOR, "pull": THEORY_COLOR}
TALL_SIZE = (6.0, 5.4)


def _finish(fig, axes, path: Path) -> Path:
    for ax in np.atleast_1d(axes):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_welch(series: dict[str, tuple[np.ndarray, np.ndarray]], settle: dict[str, int | None],
               outdir: Path, T_w: int, half_window: int) -> list[Path]:
    """Welch's procedure: daily mean over replications and its moving average, one panel per policy.

    `series[policy] = (mean over replications, moving average)`; `settle[policy]` is the warm-up day.
    """
    names = list(series)
    fig, axes = plt.subplots(len(names), 1, figsize=(6.0, 2.9 * len(names)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, name in zip(axes, names):
        mean, smoothed = series[name]
        color = POLICY_COLOR.get(name, HIST_COLOR)
        ax.plot(np.arange(len(mean)), mean, color=color, alpha=0.45, linewidth=0.8, label="середнє за реплікаціями")
        ax.plot(np.arange(len(smoothed)), smoothed, color="black", linewidth=1.6,
                label=f"ковзне середнє (вікно {2 * half_window + 1} діб)")
        ax.axvline(T_w, color="grey", linestyle=":", label=f"T_w = {T_w}")
        if settle.get(name) is not None:
            ax.axvline(settle[name], color="black", linestyle="--", label=f"вихід на режим: доба {settle[name]}")
        ax.set_title(POLICY_LABEL.get(name, name), fontsize=10)
        ax.set_ylabel("запас у наявності, од.")
        ax.legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("доба")
    return [_finish(fig, axes, outdir / "welch.png")]


def plot_calibration(trace: dict[str, list[tuple[float, float, float]]], target: float,
                     outdir: Path) -> list[Path]:
    """Bisection trace β(θ) and Ī(θ) per policy; `trace[policy]` is a list of (θ, β, Ī) in step order."""
    paths = []
    for name, rows in trace.items():
        theta, beta, inv = (np.array(c, dtype=float) for c in zip(*rows))
        order = np.argsort(theta)
        fig, axes = plt.subplots(2, 1, figsize=TALL_SIZE, sharex=True)
        color = POLICY_COLOR.get(name, HIST_COLOR)
        axes[0].plot(theta[order], beta[order], "o-", color=color, markersize=3, linewidth=0.8)
        axes[0].axhline(target, color="grey", linestyle="--", label=f"β* = {target:g}")
        axes[0].set_ylabel("β, рівень доступності")
        axes[0].legend(frameon=False)
        axes[0].set_title(f"Калібрування: {POLICY_LABEL.get(name, name)}", fontsize=10)
        axes[1].plot(theta[order], inv[order], "o-", color=color, markersize=3, linewidth=0.8)
        axes[1].set_ylabel("Ī, запас у наявності, од.")
        axes[1].set_xlabel("k" if name == "push" else "f")
        paths.append(_finish(fig, axes, outdir / f"calibration_{name}.png"))
    return paths


def plot_run(daily: dict[str, dict[str, np.ndarray]], T_w: int, outdir: Path) -> list[Path]:
    """Network on-hand and in-transit stock per day, one replication, policies on common inputs."""
    fig, axes = plt.subplots(2, 1, figsize=TALL_SIZE, sharex=True)
    for name, cols in daily.items():
        color = POLICY_COLOR.get(name, HIST_COLOR)
        on_hand = cols["on_hand_cw"] + sum(v for k, v in cols.items() if k.startswith("on_hand_r"))
        transit = cols["in_transit_cw"] + sum(v for k, v in cols.items() if k.startswith("in_transit_r"))
        axes[0].plot(on_hand, color=color, linewidth=0.8, label=POLICY_LABEL.get(name, name))
        axes[1].plot(transit, color=color, linewidth=0.8, label=POLICY_LABEL.get(name, name))
    for ax in axes:
        ax.axvline(T_w, color="grey", linestyle=":", label=f"T_w = {T_w}")
    axes[0].set_ylabel("запас у наявності, од.")
    axes[1].set_ylabel("запас у дорозі, од.")
    axes[1].set_xlabel("доба")
    axes[0].legend(frameon=False, fontsize=8)
    return [_finish(fig, axes, outdir / "run_trajectories.png")]


# -- regenerate every chapter-5 figure from the data files of `python -m src ...` -----------------
def plot_monotonicity(data, outdir: Path) -> Path:
    """Figure 5.1: β(θ) and Ī(θ) with 95 % confidence intervals for push (θ = k) and pull (θ = f).

    `data[policy]` is a list of (θ, Summary of β, Summary of Ī).
    """
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    for col, (policy, symbol) in enumerate((("push", "k"), ("pull", "f"))):
        pts = data[policy]
        theta = np.array([p[0] for p in pts])
        for row, (idx, label, scale) in enumerate(((1, "β", 1.0), (2, "Ī, тис. од.", 1e-3))):
            mean = np.array([p[idx].mean for p in pts]) * scale
            half = np.nan_to_num(np.array([p[idx].half_width for p in pts])) * scale
            ax = axes[row, col]
            ax.errorbar(theta, mean, yerr=half, marker="o", ms=3, capsize=2, color=POLICY_COLOR[policy])
            ax.set_xlabel(symbol)
            ax.set_ylabel(label)
            if row == 0:
                ax.set_title(POLICY_LABEL[policy])
            ax.grid(alpha=0.3)
    return _finish(fig, axes.ravel(), outdir / "fig5_1_monotonicity.png")


def plot_interactions(runs, analysis, outdir: Path) -> Path:
    """Figure 6.1: interaction plots X1×X2 and X1×X3 for the response Ī.

    Each point is the mean of Ī over the two levels of the other environment factor (2n observations);
    bars are 95 % confidence intervals from the pooled variance s²_y of the design.
    """
    half = analysis.t_crit * np.sqrt(analysis.s2_y / (2 * analysis.n)) / 1e3
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    panels = ((1, "spread", "c (варіативність морського транзиту, X2)", "а) взаємодія X1×X2"),
              (2, "kappa", "κ (амплітуда сезонності, X3)", "б) взаємодія X1×X3"))
    for ax, (col, attr, xlabel, title) in zip(axes, panels):
        for policy in ("push", "pull"):
            levels = sorted({getattr(r, attr) for r in runs})
            means = [np.mean([v for r, v in zip(runs, analysis.mean)
                              if r.policy == policy and getattr(r, attr) == lv]) / 1e3 for lv in levels]
            ax.errorbar(levels, means, yerr=half, marker="o", capsize=3, color=POLICY_COLOR[policy],
                        label=POLICY_LABEL[policy])
            ax.set_xticks(levels, [f"{lv:g}".replace(".", ",") for lv in levels])
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Ī, тис. од.")
    axes[0].legend(frameon=False)
    return _finish(fig, axes, outdir / "fig6_1_interactions.png")


def read_columns(path: Path) -> dict[str, np.ndarray]:
    """CSV with a header row -> {column: float array}; empty cells become NaN."""
    import csv

    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        data = [[float(x) if x != "" else np.nan for x in row] for row in reader]
    return {name: np.array(col) for name, col in zip(header, zip(*data))} if data else {}


def make_figures(outputs: Path, figures: Path, T_w: int, half_window: int, target: float) -> list[Path]:
    """Every figure whose data file exists in `outputs`; returns the files written."""
    import csv
    import json

    written: list[Path] = []
    if (outputs / "welch.csv").exists():
        cols = read_columns(outputs / "welch.csv")
        info = json.loads((outputs / "welch.json").read_text(encoding="utf-8"))
        names = [n for n in info["policies"]]
        series = {n: (cols[f"mean_{n}"], cols[f"smoothed_{n}"][~np.isnan(cols[f"smoothed_{n}"])])
                  for n in names}
        settle = {n: info["policies"][n]["settle_day"] for n in names}
        written += plot_welch(series, settle, figures, T_w, info["half_window"])
    if (outputs / "calibration_trace.csv").exists():
        trace: dict[str, list] = {}
        with (outputs / "calibration_trace.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                trace.setdefault(row["policy"], []).append(
                    (float(row["theta"]), float(row["beta"]), float(row["I_mean"])))
        written += plot_calibration(trace, target, figures)
    daily = {n: read_columns(outputs / f"daily_state_{n}.csv") for n in ("push", "pull")
             if (outputs / f"daily_state_{n}.csv").exists()}
    if daily:
        written += plot_run(daily, T_w, figures)
    return written


def main() -> None:
    from .config import DEFAULT

    files = make_figures(Path("outputs"), Path("figures"), DEFAULT.horizon.T_w, DEFAULT.welch.half_window,
                         DEFAULT.horizon.beta_target)
    print(f"{len(files)} figures in figures/" if files else "no data files in outputs/: run welch, "
          "calibrate and run --trace first")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
