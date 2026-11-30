"""Full factorial experiment 2³ of chapter 7: runs, regression and analysis of variance.

Factors (coded −1 / +1, `DoeParams`): X1 policy (−1 push, +1 pull), X2 spread of the sea transit,
X3 seasonality amplitude κ. In each of the four (X2, X3) points both policies are calibrated to
β* by bisection (4.30) on the same input paths (replications 0 … n − 1, common random numbers), and
the response y = Ī (4.28) at θ* is estimated on n further replications (`DoeParams.rep_offset` …),
again the same for both policies. Rows are in the standard (Yates) order: x1 changes fastest.

Statistical processing (report section 7.4):
  Cochran      G = max s²_u / Σ s²_u against G_crit(α; n − 1; N)                      (7.2)
  regression   y = b0 + Σ b_j x_j + interactions, b_j = Σ_u x_ju ȳ_u / N                (7.1), (7.3)
  Student      t_j = |b_j| / s_b, s_b = √(s²_y / (N n)), s²_y = Σ s²_u / N             (7.4)
  Fisher       F = s²_ad / s²_y, s²_ad = n Σ (ȳ_u − ŷ_u)² / (N − d) for the reduced model (7.5)
  ANOVA        SS_j = N n b_j², SS_error = (n − 1) Σ s²_u, df_error = N (n − 1)
The saturated model (all 8 coefficients) has N − d = 0, so adequacy is tested on the reduced model
only; when every coefficient is significant the Fisher test is not applicable (reported as such).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import stats

from ..config import Config
from ..inputs.paths import build_inputs
from ..rng import Streams
from ..scenarios import factor_values, scenario
from ..stats.metrics import Result
from .calibrate import build_paths, calibrate, evaluate

POLICY_OF_X1 = {-1: "push", 1: "pull"}
EFFECTS = ("b0", "b1", "b2", "b3", "b12", "b13", "b23", "b123")


# -- design ------------------------------------------------------------------------------------------
def design_matrix() -> np.ndarray:
    """Coded levels (x1, x2, x3) of the 2³ points in the standard (Yates) order, shape (8, 3)."""
    return np.array([(x1, x2, x3) for x3, x2, x1 in product((-1, 1), repeat=3)], dtype=int)


def effect_columns(X: np.ndarray) -> np.ndarray:
    """Columns of the full model: 1, x1, x2, x3, x1x2, x1x3, x2x3, x1x2x3 → shape (N, 8)."""
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    return np.column_stack([np.ones(len(X)), x1, x2, x3, x1 * x2, x1 * x3, x2 * x3, x1 * x2 * x3])


# -- runs --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PointRun:
    """One row of the design: calibration and the evaluation replications."""

    x: tuple[int, int, int]          # coded x1, x2, x3
    policy: str
    spread: float                    # natural value of X2, c
    kappa: float                     # natural value of X3, κ
    parameter: str                   # "k" or "f"
    theta: float                     # θ* of (4.30)
    status: str
    beta_cal: float                  # β(θ*) on the calibration replications
    n_evals: int                     # evaluations made by the bisection
    results: tuple[Result, ...]      # evaluation replications

    def values(self, metric: str) -> np.ndarray:
        return np.array([getattr(r, metric) for r in self.results], dtype=float)


def _scenario_job(args) -> list[PointRun]:
    cfg, x2, x3 = args
    d = cfg.doe
    scfg = scenario(cfg, x2, x3)
    spread, kappa = factor_values(cfg, x2, x3)
    cal_paths = build_paths(scfg, d.n_rep)
    eval_paths = [build_inputs(scfg, Streams(scfg.random.base_seed, d.rep_offset + r)) for r in range(d.n_rep)]
    runs = []
    for x1, policy in sorted(POLICY_OF_X1.items()):
        cal = calibrate(scfg, policy, paths=cal_paths)
        ev = evaluate(scfg, policy, cal.theta, eval_paths)
        runs.append(PointRun(x=(x1, x2, x3), policy=policy, spread=spread, kappa=kappa,
                             parameter=cal.parameter, theta=cal.theta, status=cal.status.value,
                             beta_cal=cal.evaluation.beta, n_evals=len(cal.trace), results=ev.results))
    return runs


def run_doe(cfg: Config, workers: int = 1) -> list[PointRun]:
    """All 8 rows in the order of `design_matrix()`. The four (X2, X3) points run in parallel."""
    if workers < 1:
        raise ValueError("workers: at least one")
    points = [(x2, x3) for x3, x2 in product((-1, 1), repeat=2)]
    jobs = [(cfg, x2, x3) for x2, x3 in points]
    if workers == 1:
        done = [_scenario_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            done = list(pool.map(_scenario_job, jobs))
    by_x = {run.x: run for pair in done for run in pair}
    return [by_x[tuple(int(v) for v in row)] for row in design_matrix()]


# -- analysis ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AnovaRow:
    source: str
    SS: float
    df: int
    MS: float
    F: float                         # NaN for the error and total rows
    p: float
    share: float                     # SS / SS_total


@dataclass(frozen=True)
class Analysis:
    X: np.ndarray                    # (N, 3) coded design
    Z: np.ndarray                    # (N, 8) model columns
    y: np.ndarray                    # (N, n) observations
    mean: np.ndarray                 # ȳ_u
    var: np.ndarray                  # s²_u
    alpha: float
    G: float                         # Cochran
    G_crit: float
    s2_y: float                      # reproducibility variance
    b: np.ndarray                    # (8,) coefficients
    s_b: float
    t: np.ndarray                    # (8,) |b_j| / s_b
    t_crit: float
    significant: np.ndarray          # (8,) bool
    y_hat: np.ndarray                # reduced model at the design points
    s2_ad: float                     # NaN if N − d = 0
    F: float
    F_crit: float
    df_ad: int
    anova: tuple[AnovaRow, ...]

    @property
    def N(self) -> int:
        return self.y.shape[0]

    @property
    def n(self) -> int:
        return self.y.shape[1]

    @property
    def homogeneous(self) -> bool:
        return self.G < self.G_crit

    @property
    def adequate(self) -> bool | None:
        """None when the reduced model is still saturated (Fisher test not applicable)."""
        return None if self.df_ad == 0 else bool(self.F < self.F_crit)

    def policy_difference(self, x2: int, x3: int, reduced: bool = True) -> float:
        """ŷ(pull) − ŷ(push) at (x2, x3) = 2 (b1 + b12 x2 + b13 x3 + b123 x2 x3)."""
        b = np.where(self.significant, self.b, 0.0) if reduced else self.b
        return float(2 * (b[1] + b[4] * x2 + b[5] * x3 + b[7] * x2 * x3))


def cochran_critical(alpha: float, n_groups: int, df: int) -> float:
    """Critical value of Cochran's G for `n_groups` variances with `df` degrees of freedom each."""
    F = stats.f.ppf(1 - alpha / n_groups, df, df * (n_groups - 1))
    return float(1 / (1 + (n_groups - 1) / F))


def analyse(X: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> Analysis:
    """Cochran, regression with Student and Fisher tests, and ANOVA for a replicated 2^k design."""
    y = np.asarray(y, dtype=float)
    N, n = y.shape
    if n < 2:
        raise ValueError("analyse: at least two replications per point")
    Z = effect_columns(np.asarray(X))
    if Z.shape[0] != N:
        raise ValueError("analyse: X and y have different numbers of points")
    mean = y.mean(axis=1)
    var = y.var(axis=1, ddof=1)
    G = float(var.max() / var.sum())
    G_crit = cochran_critical(alpha, N, n - 1)
    s2_y = float(var.mean())
    b = Z.T @ mean / N
    s_b = float(np.sqrt(s2_y / (N * n)))
    df_e = N * (n - 1)
    t = np.abs(b) / s_b
    t_crit = float(stats.t.ppf(1 - alpha / 2, df_e))
    significant = t > t_crit
    y_hat = Z @ np.where(significant, b, 0.0)
    d = int(significant.sum())
    df_ad = N - d
    if df_ad > 0:
        s2_ad = float(n * np.sum((mean - y_hat) ** 2) / df_ad)
        F = s2_ad / s2_y
        F_crit = float(stats.f.ppf(1 - alpha, df_ad, df_e))
    else:
        s2_ad = F = F_crit = float("nan")
    SS_e = float((n - 1) * var.sum())
    MS_e = SS_e / df_e
    SS_tot = float(np.sum((y - y.mean()) ** 2))
    rows = []
    for j in range(1, len(EFFECTS)):
        SS = float(N * n * b[j] ** 2)
        Fj = SS / MS_e
        rows.append(AnovaRow(EFFECTS[j], SS, 1, SS, Fj, float(stats.f.sf(Fj, 1, df_e)), SS / SS_tot))
    nan = float("nan")
    rows.append(AnovaRow("error", SS_e, df_e, MS_e, nan, nan, SS_e / SS_tot))
    rows.append(AnovaRow("total", SS_tot, N * n - 1, nan, nan, nan, 1.0))
    return Analysis(X=np.asarray(X), Z=Z, y=y, mean=mean, var=var, alpha=alpha, G=G, G_crit=G_crit,
                    s2_y=s2_y, b=b, s_b=s_b, t=t, t_crit=t_crit, significant=significant, y_hat=y_hat,
                    s2_ad=s2_ad, F=F, F_crit=F_crit, df_ad=df_ad, anova=tuple(rows))


def response_matrix(runs: list[PointRun], metric: str = "I_mean") -> np.ndarray:
    """(N, n) observations of `metric` in the order of `runs`."""
    return np.vstack([r.values(metric) for r in runs])
