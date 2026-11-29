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
    a: float | None = None
    b: float | None = None
    g: float | None = None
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
    """Initial state of the network at t = 0 (ASSUMPTION).

    The report only says the initial state is "conditional" (section 3.7) and defers the values
    I_0,i, I_0,CW to chapter 5. Provisional policy-independent rule: a region starts with
    `region_cover_days` of mean demand on hand, the CW with `cw_cover_days` of network demand,
    nothing is in transit to the regions, and every batch of the initial CW pipeline holds one
    review period of network demand (R_c · Σ μ_i). Revisit when chapter 5 fixes the initial state.
    """

    region_cover_days: float = 14.0
    cw_cover_days: float = 14.0

    def __post_init__(self) -> None:
        if self.region_cover_days < 0 or self.cw_cover_days < 0:
            raise ValueError("cover days must be non-negative")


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
