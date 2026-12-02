"""Sample check of the input generators against their theoretical laws (report chapter 5).

Shared by tests/test_generators.py and `python -m src check-inputs`. Labels in the returned
table are Ukrainian because the table goes into the report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ..config import Config, Tri
from .demand import nb_params, sample_demand
from .leadtime import Lc_moments, sample_Lc_components, sample_Lr, tri_inv
from ..rng import Streams, demand_stream


def within_se(x: np.ndarray, expected: float, sd: float, z: float) -> bool:
    """|x̄ − E| < z·σ/√n."""
    return abs(float(np.mean(x)) - expected) < z * sd / np.sqrt(len(x))


def var_within_se(x: np.ndarray, expected_var: float, z: float) -> bool:
    """|s² − D| < z·SE(s²), SE(s²) ≈ √((μ₄ − s⁴)/n) estimated from the sample."""
    dev = x - x.mean()
    s2 = float(np.mean(dev ** 2))
    se = np.sqrt((np.mean(dev ** 4) - s2 ** 2) / len(x))
    return abs(s2 - expected_var) < z * se


def triang(t: Tri):
    """scipy.stats frozen Tri(a, m, b)."""
    return stats.triang(c=(t.m - t.a) / (t.b - t.a), loc=t.a, scale=t.b - t.a)


def chi2_discrete(sample: np.ndarray, dist, min_expected: float) -> float:
    """χ² goodness-of-fit p-value for an integer sample against a frozen scipy discrete law.

    Values are grouped into consecutive cells, each with expected count ≥ min_expected; the two
    tails are merged into the end cells.
    """
    n = len(sample)
    lo, hi = int(sample.min()), int(sample.max())
    edges = [lo]
    acc = dist.cdf(lo - 1) * n         # left tail goes into the first cell
    for v in range(lo, hi + 1):
        acc += dist.pmf(v) * n
        if acc >= min_expected and v < hi:
            edges.append(v + 1)
            acc = 0.0
    if len(edges) > 1 and acc < min_expected:
        edges.pop()                    # merge a small last cell into the previous one
    bins = np.asarray(edges + [hi + 1])
    observed = np.histogram(sample, bins=bins)[0]
    cdf = dist.cdf(bins - 1)
    cdf[0], cdf[-1] = 0.0, 1.0
    expected = np.diff(cdf) * n
    return float(stats.chisquare(observed, expected).pvalue)


@dataclass
class CheckRow:
    name: str          # quantity (report notation)
    law: str           # distribution (Ukrainian)
    mean_th: float
    sd_th: float
    sample: np.ndarray
    test: str          # "K-S", "χ²" or "—"
    pvalue: float      # NaN when no goodness-of-fit test applies
    dist: object = None  # frozen scipy law for the plot, or None

    @property
    def mean_emp(self) -> float:
        return float(np.mean(self.sample))

    @property
    def sd_emp(self) -> float:
        return float(np.std(self.sample))


def _ks(sample, dist) -> float:
    return float(stats.kstest(sample, dist.cdf).pvalue)


def check_inputs(cfg: Config, rep: int = 0) -> list[CheckRow]:
    """Draw n = cfg.check.n_samples variates of each input and compare with theory."""
    n = cfg.check.n_samples
    lt = cfg.leadtime
    streams = Streams(cfg.random.base_seed, rep)
    comp = sample_Lc_components(streams, lt, n)
    rows: list[CheckRow] = []

    prod = stats.uniform(loc=lt.L_prod_a, scale=lt.L_prod_b - lt.L_prod_a)
    rows.append(CheckRow("L_вир", f"U({lt.L_prod_a:g}; {lt.L_prod_b:g})", prod.mean(), prod.std(),
                         comp["prod"], "K-S", _ks(comp["prod"], prod), prod))
    sea = stats.triang(c=(lt.sea_tri.m - lt.sea_tri.a) / (lt.sea_tri.b - lt.sea_tri.a),
                       loc=lt.sea_tri.a + lt.sea_shift, scale=lt.sea_tri.b - lt.sea_tri.a)
    rows.append(CheckRow("L_море", _tri_label(lt.sea_tri, lt.sea_shift), sea.mean(), sea.std(),
                         comp["sea"], "K-S", _ks(comp["sea"], sea), sea))

    # The customs stages alone, from a separate replication so they are new variates.
    extra = Streams(cfg.random.base_seed, rep + 1)
    for key, stream, t in (("L_баз", "L_cust_base", lt.cust_base_tri),
                           ("L_огл", "L_insp", lt.insp_tri)):
        x = tri_inv(extra[stream].random(n), t.a, t.m, t.b)
        d = triang(t)
        rows.append(CheckRow(key, _tri_label(t), d.mean(), d.std(), x, "K-S", _ks(x, d), d))

    c_mean = lt.cust_base_tri.mean + lt.p_insp * lt.insp_tri.mean
    c_var = (lt.cust_base_tri.var + lt.p_insp * (lt.insp_tri.var + lt.insp_tri.mean ** 2)
             - lt.p_insp ** 2 * lt.insp_tri.mean ** 2)
    rows.append(CheckRow("L_мит", "суміш (section 3.2)", c_mean, np.sqrt(c_var), comp["customs"],
                         "—", float("nan")))
    Lc = sum(comp.values())
    m, s = Lc_moments(lt)
    rows.append(CheckRow("L_c", "сума (3.4)", m, s, Lc, "—", float("nan")))

    c = cfg.demand.c_cv
    for i, mu in enumerate(cfg.demand.mu):
        x = sample_demand(streams[demand_stream(i)], np.full(n, mu), c)
        r, p = nb_params(mu, c)
        d = stats.nbinom(float(r), float(p))
        rows.append(CheckRow(f"D_{i + 1} (μ = {mu:g})", f"NB(r = {float(r):.2f}; p = {float(p):.4f})",
                             mu, c * mu, x, "χ²", chi2_discrete(x, d, cfg.check.chi2_min_expected), d))

    lr = sample_Lr(streams, cfg, n)
    for i, support in enumerate(cfg.delivery.L_r):
        if len(support) < 2:
            continue
        d = stats.randint(min(support), max(support) + 1)
        counts = np.array([(lr[i] == v).sum() for v in support])
        p_val = float(stats.chisquare(counts).pvalue)
        rows.append(CheckRow(f"L_r,{i + 1}", f"рівномірний дискретний {set(support)}",
                             d.mean(), d.std(), lr[i], "χ²", p_val, d))
    return rows


def _tri_label(t: Tri, shift: float = 0.0) -> str:
    label = f"Tri({t.a:g}; {t.m:g}; {t.b:g})"
    return label if shift == 0 else f"{label} + {shift:g}"
