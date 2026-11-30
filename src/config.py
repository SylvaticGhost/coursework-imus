"""Model parameters (Tables 4.1 and 4.4 of the coursework report, IMUS).

All numeric parameters are collected here; other modules contain no magic numbers.
Names match the notation of Section 4 (see Table 5.2).

Classes are immutable (frozen). For the factorial experiment (Section 7), values
are changed with dataclasses.replace, for example:

    cfg = replace(DEFAULT, demand=replace(DEFAULT.demand, kappa=0.5))

Parameters that are calibrated (k, f) or tuned on pilot runs (a, b, g) default
to None: the tables give no values for them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

REGIONS: tuple[str, ...] = ("South Florida", "Atlanta", "Tampa", "Orlando")

@dataclass(frozen=True)
class Tri:

    a: float
    m: float
    b: float

    def __post_init__(self) -> None:
        if not (self.a <= self.m <= self.b and self.a < self.b):
            raise ValueError(f"Tri: requires a <= m <= b and a < b, got {self}")

    @property
    def mean(self) -> float:
        return (self.a + self.m + self.b) / 3

    @property
    def var(self) -> float:
        """D = (a² + m² + b² − am − ab − mb) / 18 (4.10)."""
        a, m, b = self.a, self.m, self.b
        return (a * a + m * m + b * b - a * m - a * b - m * b) / 18


@dataclass(frozen=True)
class DemandParams:

    mu: tuple[float, ...] = (300.0, 298.0, 159.0, 136.0)

    s_m: tuple[float, ...] = (
        0.88, 0.83, 0.97, 0.93, 1.00, 0.96,
        0.98, 1.05, 0.96, 1.03, 1.14, 1.27,
    )
    kappa: float = 1.0
    c_cv: float = 0.3

    def __post_init__(self) -> None:
        if len(self.mu) != len(REGIONS):
            raise ValueError(f"mu: expected {len(REGIONS)} values")
        if len(self.s_m) != 12:
            raise ValueError("s_m: expected 12 monthly indices")
        if abs(sum(self.s_m) / 12 - 1.0) > 1e-6:
            raise ValueError("s_m: the mean of the indices must equal 1")
        if min(1 + self.kappa * (s - 1) for s in self.s_m) <= 0:
            raise ValueError("kappa: scaled seasonality indices are not positive")
        mu_min = min(self.mu) * min(1 + self.kappa * (s - 1) for s in self.s_m)
        if self.c_cv**2 <= 1 / mu_min:
            raise ValueError("c_cv: condition c² > 1/μ(k) for the negative binomial is violated")


@dataclass(frozen=True)
class LeadTimeParams:
    """Replenishment lead time of the central warehouse (CW): production + sea + customs + port (days)."""

    L_prod_a: float = 60.0
    L_prod_b: float = 75.0
    sea_tri: Tri = Tri(28.0, 35.0, 55.0)
    cust_base_tri: Tri = Tri(1.0, 2.0, 4.0)
    p_insp: float = 0.03
    insp_tri: Tri = Tri(1.0, 6.0, 14.0)
    L_port: float = 1.0
    # Constant added to the sea transit (factor X2, route around Africa); 0 at the base level.
    sea_shift: float = 0.0

    def __post_init__(self) -> None:
        if not self.L_prod_a < self.L_prod_b:
            raise ValueError("L_prod: requires a < b")
        if not 0.0 <= self.p_insp <= 1.0:
            raise ValueError("p_insp: probability outside [0, 1]")

    @property
    def mean_L_c(self) -> float:
        """E[L_c]; the inspection delay is added to the regular customs clearance (gives ≈ 110.4 days)."""
        return (
            (self.L_prod_a + self.L_prod_b) / 2
            + self.sea_tri.mean
            + self.sea_shift
            + self.cust_base_tri.mean
            + self.p_insp * self.insp_tri.mean
            + self.L_port
        )


@dataclass(frozen=True)
class DeliveryParams:
    """Delivery from CW to region i, days. Discrete uniform time on the given support (4.11)."""

    L_r: tuple[tuple[int, ...], ...] = ((1, 2), (1,), (1,), (1,))

    def __post_init__(self) -> None:
        if len(self.L_r) != len(REGIONS):
            raise ValueError(f"L_r: expected {len(REGIONS)} regions")
        if any(not support or min(support) < 1 for support in self.L_r):
            raise ValueError("L_r: delivery time must be an integer >= 1 day")

    def mean(self, i: int) -> float:
        """E[L_r,i] for the region with index i (0..3)."""
        return sum(self.L_r[i]) / len(self.L_r[i])

    def sd(self, i: int) -> float:
        """σ_L,i of the uniform delivery time of region i (0 for a constant, 0.5 for {1; 2}); used in (4.23)."""
        m = self.mean(i)
        return (sum((v - m) ** 2 for v in self.L_r[i]) / len(self.L_r[i])) ** 0.5


@dataclass(frozen=True)
class PushParams:
    """Push policy (R, s, S) with Holt–Winters forecasting."""

    R_r: int = 7
    R_c: int = 7
    m: int = 52
    # a, b, g: result of `forecast.tune.tune_hw` with the default `TuneParams` (rounded; tests re-run the
    # tuning). a and b sit on the lower bound of the search range: the simulated demand is stationary
    # around known seasonal indices, so a slowly adapting forecast has the smallest error.
    a: float | None = 0.001
    b: float | None = 0.001
    g: float | None = 0.048
    omega: float = 0.1
    sigma_per_mad: float = 1.25      # σ / MAD for a normal law (4.21)
    k: float | None = None

    def __post_init__(self) -> None:
        for name in ("a", "b", "g"):
            v = getattr(self, name)
            if v is not None and not 0.0 < v < 1.0:
                raise ValueError(f"{name}: requires 0 < {name} < 1")
        if not 0.0 < self.omega < 1.0:
            raise ValueError("omega: requires 0 < ω < 1")
        if self.sigma_per_mad <= 0:
            raise ValueError("sigma_per_mad: must be positive")
        if self.m < 2:
            raise ValueError("m: season length must be at least 2 weeks")


@dataclass(frozen=True)
class PullParams:
    """Pull policy (TOC / DBM)."""

    f: float | None = None
    theta_R: float = 0.5
    k_G: int = 2
    buffer_step: float = 1 / 3
    W_min: int = 7
    yellow_from: float = 1 / 3       # penetration ρ where the yellow zone starts (4.29)
    red_from: float = 2 / 3          # penetration ρ where the red zone starts (4.29)
    # Verification switch, not a model feature: False freezes every buffer at B_0 (zones are still
    # classified). Used only for the limit case "large f → β → 1" of chapter 6.
    dbm_enabled: bool = True

    def __post_init__(self) -> None:
        if self.f is not None and self.f < 1.0:
            raise ValueError("f: requires f >= 1 (2.3)")
        if not 0.0 < self.yellow_from < self.red_from < 1.0:
            raise ValueError("zones: requires 0 < yellow_from < red_from < 1")
        if not 0.0 < self.theta_R <= 1.0:
            raise ValueError("theta_R: requires 0 < θ_R <= 1")
        if self.k_G < 1:
            raise ValueError("k_G: requires k_G >= 1")
        if not 0.0 < self.buffer_step < 1.0:
            raise ValueError("buffer_step: requires 0 < step < 1")


@dataclass(frozen=True)
class HorizonParams:
    T: int = 2190
    T_w: int = 365
    beta_target: float = 0.95

    def __post_init__(self) -> None:
        if not 0 < self.T_w < self.T:
            raise ValueError("requires 0 < T_w < T")


@dataclass(frozen=True)
class InitialStateParams:
    """Initial state of the network at t = 0 (report section 5.6).

    Policy-independent: a region starts with `region_cover_days` of the mean demand of the first
    month on hand, I_0,i = 14·μ_i(1) = (3696, 3671, 1959, 1676); the CW with `cw_cover_days` of network
    demand, I_0,CW = 11 002; nothing is in transit to the regions; the CW pipeline holds the batches
    ordered at the reviews on days −R_c, −2R_c, …, each R_c·Σμ_i(1) = 5501 units, arriving ⌈L_c⌉ days
    after its order (lead times from the separate `init` stream).
    """

    region_cover_days: float = 14.0
    cw_cover_days: float = 14.0

    def __post_init__(self) -> None:
        if self.region_cover_days < 0 or self.cw_cover_days < 0:
            raise ValueError("cover days must be non-negative")


@dataclass(frozen=True)
class TuneParams:
    """Choice of the Holt–Winters smoothing constants a, b, g, `forecast/tune.py` (`tune-hw`).

    The constants minimise the one-step mean squared forecast error of the weekly regional demand over
    the whole horizon of `n_rep` *pilot* replications (stream numbers `rep_offset` … `rep_offset + n_rep − 1`,
    disjoint from the replications of the experiments). A single year cannot identify g: the seasonal
    coefficients of year 1 are used for the first time in year 2.
    """

    n_rep: int = 5
    rep_offset: int = 1000
    bounds: tuple[float, float] = (1e-3, 0.9)      # admissible range of each of a, b, g (0 < · < 1)
    grid_points: int = 5                           # log-spaced starting grid per parameter

    def __post_init__(self) -> None:
        if self.n_rep < 1 or self.rep_offset < 0 or self.grid_points < 2:
            raise ValueError("tune: requires n_rep >= 1, rep_offset >= 0, grid_points >= 2")
        if not 0.0 < self.bounds[0] < self.bounds[1] < 1.0:
            raise ValueError("tune: requires 0 < bounds[0] < bounds[1] < 1")


@dataclass(frozen=True)
class CalibrationParams:
    """Calibration of the control parameter to β* by bisection (4.35), `experiment/calibrate.py`.

    n_rep = 10: (6.2) on a pilot of 10 replications requires at most 6 (report section 6.7). The ranges bound the
    bisection (report section 4.6). f ≥ 1 as in (2.3). k may be negative: with tuned a, b, g push already
    gives β ≈ 0.98 at k = 0, and β* = 0.95 needs s below the expected demand over L + R (k* ≈ −0.4). Below
    k ≈ −2 the CW forecast of regional orders breaks down (`ForecastError`), hence the lower end −1.5.
    """

    n_rep: int = 10
    tol: float = 1e-3                          # width of the final bracket, in units of θ
    k_range: tuple[float, float] = (-1.5, 6.0)
    f_range: tuple[float, float] = (1.0, 4.0)

    def __post_init__(self) -> None:
        if self.n_rep < 1:
            raise ValueError("n_rep: at least one replication")
        if self.tol <= 0:
            raise ValueError("tol: must be positive")
        for name in ("k_range", "f_range"):
            lo, hi = getattr(self, name)
            if not lo < hi:
                raise ValueError(f"{name}: requires lo < hi")


@dataclass(frozen=True)
class WelchParams:
    """Welch's procedure for the warm-up length (section 1.2, `experiment/welch.py`, `welch` command).

    Pilot replications use their own stream numbers (`rep_offset` …, disjoint from tuning 1000+ and from
    the experiments). The output series is the daily on-hand stock of the network averaged over the
    replications, smoothed by a centred moving average of width 2·`half_window` + 1 (the default, 365 days,
    removes the annual season). The warm-up ends where the smoothed curve stays within `tol` (relative)
    of its long-run level, the mean of its second half. tol = 10 % is above the slow noise of the mean
    of 10 replications (the smoothed push curve wanders by about ±7 % because of the 110-day sea lead time).
    The policies run at `k_mid`, `f_mid` (report section 5.6: k = 0, f = 1.2). The first `half_window`
    days use a symmetric window shortened to the available data; the last `half_window` days are not
    smoothed (section 5.6, after (5.1)).
    """

    n_rep: int = 10
    rep_offset: int = 2000
    half_window: int = 182
    tol: float = 0.10
    k_mid: float = 0.0
    f_mid: float = 1.2

    def __post_init__(self) -> None:
        if self.n_rep < 1 or self.rep_offset < 0 or self.half_window < 1:
            raise ValueError("welch: requires n_rep >= 1, rep_offset >= 0, half_window >= 1")
        if self.tol <= 0:
            raise ValueError("welch: tol must be positive")
        if self.f_mid < 1.0:
            raise ValueError("welch: f_mid >= 1")


@dataclass(frozen=True)
class VerifyParams:
    """Verification runs of chapter 6 (`experiment/verify.py`, command `verify`).

    Replications use their own stream numbers (`rep_offset` …, disjoint from calibration 0+, tuning 1000+
    and Welch 2000+). The pilot of `n0` replications gives the number of replications (6.2) for the
    precision `eps_beta` (absolute, β) and `eps_rel` (relative, Ī and Ī_tr). Limit cases move one input
    or control parameter at a time; `k_grid` / `f_grid` are the points of the monotonicity check.
    """

    rep_offset: int = 3000
    n0: int = 10
    eps_beta: float = 0.005
    eps_rel: float = 0.03
    k_high: float = 6.0
    k_low: float = -1.5
    f_high: float = 4.0
    sea_shift: float = 12.0          # high level of X2: route around Africa (+10–14 days)
    demand_scale: float = 2.0
    k_grid: tuple[float, ...] = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    f_grid: tuple[float, ...] = (1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0)
    n_Lc_samples: int = 1_000_000    # Monte Carlo sample for E[⌈L_c⌉] in Little's law (6.1)
    mutation_day: int = 100          # day on which the mutation tests break the bookkeeping

    def __post_init__(self) -> None:
        if self.n0 < 2 or self.rep_offset < 0:
            raise ValueError("verify: requires n0 >= 2 and rep_offset >= 0")
        if self.eps_beta <= 0 or self.eps_rel <= 0:
            raise ValueError("verify: precisions must be positive")


@dataclass(frozen=True)
class RandomParams:
    """Random number generation (rng.py). base_seed is a free choice, fixed for reproducibility."""

    base_seed: int = 21


@dataclass(frozen=True)
class CheckParams:
    """Sample check of the input generators (tests, `python -m src check-inputs`, chapter 6)."""

    n_samples: int = 100_000
    alpha: float = 1e-3          # goodness-of-fit tests pass when p > alpha
    z_tol: float = 4.0           # |x̄ − E| < z_tol · σ / √n
    chi2_min_expected: float = 5.0
    hist_bins: int = 60


@dataclass(frozen=True)
class Config:
    demand: DemandParams = field(default_factory=DemandParams)
    leadtime: LeadTimeParams = field(default_factory=LeadTimeParams)
    delivery: DeliveryParams = field(default_factory=DeliveryParams)
    push: PushParams = field(default_factory=PushParams)
    pull: PullParams = field(default_factory=PullParams)
    horizon: HorizonParams = field(default_factory=HorizonParams)
    initial: InitialStateParams = field(default_factory=InitialStateParams)
    calibration: CalibrationParams = field(default_factory=CalibrationParams)
    tune: TuneParams = field(default_factory=TuneParams)
    welch: WelchParams = field(default_factory=WelchParams)
    verify: VerifyParams = field(default_factory=VerifyParams)
    random: RandomParams = field(default_factory=RandomParams)
    check: CheckParams = field(default_factory=CheckParams)

    @property
    def N(self) -> int:
        return len(self.demand.mu)

    @property
    def R_c(self) -> int:
        """CW review period R_c, days; the same for both policies (Table 3.2, event 6)."""
        return self.push.R_c

    def T_rep_region(self, i: int) -> float:
        """T_rep,i = 1 + E[L_r,i] (4.26): 2 days; 2.5 for South Florida."""
        return 1 + self.delivery.mean(i)

    @property
    def T_rep_cw(self) -> float:
        """T_rep,CW = R_c + E[L_c] (4.26), ≈ 117 days."""
        return self.push.R_c + self.leadtime.mean_L_c

    def W_region(self, i: int) -> int:
        """W_i = max(⌈T_rep,i⌉, 7) (4.30)."""
        return max(ceil(self.T_rep_region(i)), self.pull.W_min)

    @property
    def W_cw(self) -> int:
        """W_CW = ⌈T_rep,CW⌉ (4.30)."""
        return ceil(self.T_rep_cw)


DEFAULT = Config()
