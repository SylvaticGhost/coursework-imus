"""Input generator checks (report section 6: sample check of the distributions).

Means/variances: |x̄ − E| < z_tol·σ/√n. Goodness of fit: p > alpha at n = n_samples.
Seeds are fixed, so the tests are deterministic.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from src.config import DEFAULT, Tri
from src.inputs.calendar import (DAYS_IN_MONTH, DAYS_IN_YEAR, month_of_day, mu_path,
                                    scaled_indices)
from src.inputs.check import chi2_discrete, triang, var_within_se, within_se
from src.inputs.demand import demand_path, nb_params, sample_demand
from src.inputs.leadtime import (Lc_bounds, Lc_moments, customs, sample_Lc,
                                    sample_Lc_components, sample_Lr, tri_inv, uniform)
from src.inputs.paths import build_inputs
from src.rng import Streams

CHK = DEFAULT.check
N = CHK.n_samples
Z = CHK.z_tol
ALPHA = CHK.alpha
SEED = DEFAULT.random.base_seed
LT = DEFAULT.leadtime


def gen(rep: int = 0, name: str = "init") -> np.random.Generator:
    return Streams(SEED, rep)[name]


# 1 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("a,m,b", [(28, 35, 55), (1, 2, 4), (1, 6, 14), (0, 0, 1), (0, 1, 1)])
def test_tri_inv_matches_scipy(a, m, b):
    x = tri_inv(gen().random(N), a, m, b)
    assert x.min() >= a and x.max() <= b
    assert stats.kstest(x, triang(Tri(a, m, b)).cdf).pvalue > ALPHA


def test_tri_inv_edge_values():
    u = np.array([0.0, 0.5, 1.0 - 1e-12])
    assert np.all(np.isfinite(tri_inv(u, 0, 0, 1)))
    assert np.all(np.isfinite(tri_inv(u, 0, 1, 1)))


# 2 ------------------------------------------------------------------------------------------
def test_uniform_production():
    a, b = LT.L_prod_a, LT.L_prod_b
    x = uniform(gen().random(N), a, b)
    assert x.min() >= a and x.max() <= b
    assert stats.kstest(x, stats.uniform(loc=a, scale=b - a).cdf).pvalue > ALPHA


# 3 ------------------------------------------------------------------------------------------
def test_customs_mixture():
    s = Streams(SEED, 0)
    flag_rng = Streams(SEED, 0)["insp_flag"]
    x = customs(s["L_cust_base"], s["insp_flag"], s["L_insp"], N,
                LT.p_insp, LT.cust_base_tri, LT.insp_tri)
    mean = LT.cust_base_tri.mean + LT.p_insp * LT.insp_tri.mean
    m2 = LT.insp_tri.var + LT.insp_tri.mean ** 2
    var = LT.cust_base_tri.var + LT.p_insp * m2 - LT.p_insp ** 2 * LT.insp_tri.mean ** 2
    assert mean == pytest.approx(2.543, abs=1e-3)
    assert var == pytest.approx(2.03, abs=5e-3)
    assert within_se(x, mean, np.sqrt(var), Z)
    assert var_within_se(x, var, Z)
    assert x.max() <= LT.cust_base_tri.b + LT.insp_tri.b
    share = np.mean(flag_rng.random(N) < LT.p_insp)   # same flags as used above
    p = LT.p_insp
    assert abs(share - p) < Z * np.sqrt(p * (1 - p) / N)


# 4 ------------------------------------------------------------------------------------------
def test_Lc_before_rounding():
    mean, sd = Lc_moments(LT)
    assert mean == pytest.approx(110.38, abs=0.01)
    assert mean == pytest.approx(LT.mean_L_c)
    assert sd == pytest.approx(7.31, abs=0.01)
    assert Lc_bounds(LT) == (90.0, 149.0)
    x = sample_Lc(Streams(SEED, 0), LT, N)
    assert within_se(x, mean, sd, Z)
    assert var_within_se(x, sd ** 2, Z)
    assert x.min() >= 90 and x.max() <= 149


# 5 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mu", [113.0, 300.0, 381.0])
def test_negative_binomial(mu):
    c = DEFAULT.demand.c_cv
    x = sample_demand(gen(), np.full(N, mu), c)
    assert within_se(x, mu, c * mu, Z)
    assert var_within_se(x.astype(float), (c * mu) ** 2, Z)
    assert np.std(x) / np.mean(x) == pytest.approx(c, rel=0.02)
    r, p = nb_params(mu, c)
    assert chi2_discrete(x, stats.nbinom(float(r), float(p)), CHK.chi2_min_expected) > ALPHA


# 6 ------------------------------------------------------------------------------------------
def test_nb_params_rejects_low_mean():
    c = DEFAULT.demand.c_cv
    with pytest.raises(ValueError):
        nb_params(1 / c ** 2, c)                  # c² = 1/μ exactly
    with pytest.raises(ValueError):
        nb_params([300.0, 10.0], c)


# 7 ------------------------------------------------------------------------------------------
def test_seasonality():
    d = DEFAULT.demand
    T = DEFAULT.horizon.T
    mu = mu_path(d.mu, d.s_m, d.kappa, T)
    D = demand_path(Streams(SEED, 0), mu, d.c_cv)
    ratio = D / np.asarray(d.mu)[:, None]
    month = month_of_day(np.arange(T))
    for m_idx, s in enumerate(d.s_m):
        r = ratio[:, month == m_idx].ravel()
        assert within_se(r, s, d.c_cv * s, Z), m_idx

    flat = mu_path(d.mu, d.s_m, 0.0, T)
    assert np.all(flat == np.asarray(d.mu)[:, None])

    # Mean over months is exactly 1 for any κ; the day-weighted annual mean is 1 + κ·δ,
    # δ ≈ 0.0014 (short low February), see inputs/calendar.py.
    w = np.asarray(DAYS_IN_MONTH) / DAYS_IN_YEAR
    delta = float(np.dot(w, np.asarray(d.s_m) - 1))
    assert delta == pytest.approx(0.0014, abs=1e-4)
    for kappa in (0.0, 0.5, 1.0, 2.0):
        s = scaled_indices(d.s_m, kappa)
        assert s.mean() == pytest.approx(1.0)
        assert np.dot(w, s) == pytest.approx(1 + kappa * delta)
    with pytest.raises(ValueError):
        scaled_indices(d.s_m, 6.0)


# 8 ------------------------------------------------------------------------------------------
def test_calendar():
    assert DAYS_IN_YEAR == 365
    months = month_of_day(np.arange(DAYS_IN_YEAR))
    assert list(np.bincount(months)) == list(DAYS_IN_MONTH)
    assert month_of_day(0) == 0 and month_of_day(31) == 1 and month_of_day(364) == 11
    assert month_of_day(365) == 0


# 9 ------------------------------------------------------------------------------------------
def test_regional_delivery():
    lr = sample_Lr(Streams(SEED, 0), DEFAULT, N)
    assert set(np.unique(lr[0])) == {1, 2}
    share = np.mean(lr[0] == 2)
    assert abs(share - 0.5) < Z * np.sqrt(0.25 / N)
    assert np.all(lr[1:] == 1)


# 10 -----------------------------------------------------------------------------------------
def test_reproducibility():
    a = build_inputs(DEFAULT, Streams(SEED, 3))
    b = build_inputs(DEFAULT, Streams(SEED, 3))
    c = build_inputs(DEFAULT, Streams(SEED, 4))
    assert a.equals(b)
    assert not np.array_equal(a.demand, c.demand)
    assert not np.array_equal(a.Lc, c.Lc)
    T, n = DEFAULT.horizon.T, DEFAULT.N
    assert a.demand.shape == a.mu.shape == a.Lr.shape == (n, T)
    assert a.Lc.shape == (-(-T // DEFAULT.push.R_c),)
    assert a.demand.dtype.kind == a.Lc.dtype.kind == a.Lr.dtype.kind == "i"
    lo, hi = Lc_bounds(LT)
    assert a.Lc.min() >= np.ceil(lo) and a.Lc.max() <= np.ceil(hi)


# 11 -----------------------------------------------------------------------------------------
def test_stream_independence():
    base = build_inputs(DEFAULT, Streams(SEED, 0))
    for lt in (replace(LT, p_insp=0.2), replace(LT, sea_shift=12.0)):
        cfg = replace(DEFAULT, leadtime=lt)
        other = build_inputs(cfg, Streams(SEED, 0))
        assert np.array_equal(base.demand, other.demand)
        assert np.array_equal(base.Lr, other.Lr)
        assert not np.array_equal(base.Lc, other.Lc)
        p0 = sample_Lc_components(Streams(SEED, 0), LT, 1000)["prod"]
        p1 = sample_Lc_components(Streams(SEED, 0), lt, 1000)["prod"]
        assert np.array_equal(p0, p1)
    shifted = replace(LT, sea_shift=12.0)
    s0 = sample_Lc_components(Streams(SEED, 0), LT, 1000)["sea"]
    s1 = sample_Lc_components(Streams(SEED, 0), shifted, 1000)["sea"]
    assert np.allclose(s1 - s0, 12.0)


# 12 -----------------------------------------------------------------------------------------
def test_regions_independent():
    d = DEFAULT.demand
    T = N // DEFAULT.N
    D = demand_path(Streams(SEED, 0), mu_path(d.mu, d.s_m, 0.0, T), d.c_cv)
    rho = np.corrcoef(D)
    off = rho[~np.eye(len(rho), dtype=bool)]
    assert np.all(np.abs(off) < Z / np.sqrt(T))


# 13 -----------------------------------------------------------------------------------------
def test_init_residual():
    paths = build_inputs(DEFAULT, Streams(SEED, 0))
    res = paths.init_residual
    R_c = DEFAULT.push.R_c
    assert len(res) == int(np.ceil(Lc_bounds(LT)[1] / R_c))
    assert res.max() <= np.ceil(Lc_bounds(LT)[1]) - R_c


# 14 -----------------------------------------------------------------------------------------
def test_crn_shared_across_policies():
    base = build_inputs(DEFAULT, Streams(SEED, 0))
    cfg = replace(DEFAULT,
                  push=replace(DEFAULT.push, k=1.5, a=0.2, b=0.1, g=0.3),
                  pull=replace(DEFAULT.pull, f=0.7))
    assert base.equals(build_inputs(cfg, Streams(SEED, 0)))
    assert (base.N, base.T, base.n_reviews) == (DEFAULT.N, DEFAULT.horizon.T, len(base.Lc))
    assert base.n_reviews == -(-DEFAULT.horizon.T // DEFAULT.R_c)
    for name in ("demand", "Lc", "Lr"):
        with pytest.raises(ValueError):
            getattr(base, name)[0] = 0
    with pytest.raises(ValueError):
        replace(base, demand=base.demand[:, :-1])
