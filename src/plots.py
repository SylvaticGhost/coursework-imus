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
    """One histogram per checked input with its theoretical density / pmf (chapter 6)."""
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
