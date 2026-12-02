# push vs pull inventory policies in an international supply chain

Discrete-event simulation (Python + SimPy) for coursework **No. 21**, *"Development of a simulation
model: inventory management in international-trade supply chains"* (Simulation Modeling of Control
Systems, NTUU "Igor Sikorsky Kyiv Polytechnic Institute", 2026).

Topic, plan and the written chapters (problem statement, conceptual model, formalization)
live in the planning document:
<https://docs.google.com/document/d/1xho8qVYtzPs6NPwA7X37RPWqFiuil61P6LwbMLWpEk4/edit>.
The document is the source of truth for every formula, table and parameter; this repository
implements it. Formula numbers such as (3.7) refer to that document.

## What is modelled

A retailer of home textiles (prototype: a south-eastern US chain) is supplied from India and
Bangladesh. Goods go by sea to Savannah, then to one **central warehouse (CW)**, and from there by
the company's own trucks to **N = 4 regional warehouses** (South Florida, Atlanta, Tampa, Orlando).

| Aspect | Model |
|---|---|
| Item | one aggregated product group |
| Demand | negative binomial per region per day (Gamma–Poisson), CV = 0.3, monthly seasonality indices s_m, lost sales |
| CW lead time L_c | production U(60,75) + sea Tri(28,35,55) + customs (Tri(1,2,4) + 3 % inspection Tri(1,6,14)) + port 1 day; E ≈ 110.4 d, σ ≈ 7.3 d |
| CW → region lead time | 1 day; 1–2 days (equiprobable) to South Florida |
| Horizon | T = 2190 days (6 years), warm-up T_w = 365 days (refined by Welch's method) |

Two replenishment policies share one model and differ only in the control subsystem
(`Policy` interface in `src/policies/base.py`):

* **push** — periodic review (R = 7 d) with an (R, s, S) rule; s and S come from a multiplicative
  Holt–Winters forecast (m = 52 weeks) and a safety factor **k**; a short CW stock is shared
  proportionally to the regional orders (3.10).
* **pull** — Theory of Constraints: daily replenishment of regions up to buffer B, weekly for the CW
  (R_c = 7 d), static buffer B = d_max · T_rep · **f** (Dynamic Buffer Management is not modelled,
  report section 2.6), CW stock shared by buffer penetration (3.13).

**Criteria** (over days T_w+1 … T): fill rate **β** (3.14) and mean on-hand inventory **Ī** of the
network (3.15); in-transit inventory Ī_tr (section 3.6) is reported separately. The policies are compared
at **equal service level**: k and f are calibrated by bisection so that β = β\* = 0.95 (3.16), then
Ī is the response of a full 2³ factorial experiment (report chapter 6), with k and f re-calibrated in every
point:

| Factor | Meaning | −1 / +1 |
|---|---|---|
| X1 | policy | push / pull |
| X2 | spread of the sea transit around its unchanged mean, L' = μ + c·(L − μ) | c = 0.5 / 1.5 |
| X3 | seasonality amplitude κ (3.2) | 0.5 / 1.5 |

X4 (number of regions or mean CW lead time) was dropped on 30.11: changing N redistributes demand,
buffers and allocation, and a mean shift of the sea transit (route around Africa) is absorbed by both
policies (it only moves Ī_tr), see "Factorial experiment" below.

The model is formalized as a stochastic timed Petri net with priorities, inhibitor arcs and
marking-dependent arc multiplicities (3.1)–(3.6), (Д2.6)–(Д2.7); the balance invariants (Д2.6)–(Д2.7) are checked
at run time and in tests.

## Installation

Requires Python ≥ 3.11.

```
python -m venv .venv
.venv\Scripts\activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

`src/` is the package (`from src.config import DEFAULT` from tests; relative imports inside it;
CLI `python -m src ...`). Re-run `pip install -e .` if you add a new sub-package (see
`pyproject.toml`).

## Usage

| Command | Does |
|---|---|
| `python -m src check-inputs` | input generators vs theory → `outputs/inputs_check.csv`, histograms in `figures/inputs_*.png` |
| `make tune-hw` | Holt–Winters a, b, g on pilot replications → `outputs/tune_hw.json` |
| `make welch` | pilot runs, annual moving average, suggested warm-up → `outputs/welch.csv`, `welch.json` |
| `make experiment` | `calibrate` (k, f for β\* = 0.95 → `outputs/calibration.json`, `calibration_trace.csv`, `calibration_table.csv`), then `doe` |
| `make doe` | `python -m src doe`: chapter 6, 2³ design with re-calibration in every point, regression, ANOVA → `outputs/doe_runs.csv`, `doe_7_1 … 7_5_*.csv` (report tables), `doe.json`, `figures/fig6_1_interactions.png`; `--reps` = replications per point, `--workers` up to 4 |
| `make run` | `python -m src run`: both policies on common random numbers, n replications, 95 % confidence intervals → `outputs/run_summary.csv`; θ comes from `calibration.json`, or `--k` / `--f` |
| `make figures` | `python -m src.plots`: Welch, calibration and trajectory figures (Ukrainian) from the data files into `figures/` |
| `python -m src verify` | chapter 5: hand cases, mutations, invariant counts, limit cases, Little's law, monotonicity, number of replications, intervals → `outputs/verify_*.csv`, `verify.json`, `figures/fig5_1_monotonicity.png` (needs `calibration.json`; `--workers`, `--reps` = n₀, `--n`) |
| `make test` | all tests (`pytest`); the checks are specified in [tests/TEST_PLAN.md](tests/TEST_PLAN.md) |

Order for chapter 4: `tune-hw` → `welch` → `calibrate` → `run --trace` → `figures`. Common options:
`--reps N`, `--workers W` (replications in parallel; the numbers do not depend on W), `--T` / `--T-w`
(shorter horizon for quick checks), `--out DIR`, `--figures DIR`; `run --policy push|pull|both --trace`
also writes the daily state of replication 0 (`outputs/daily_state_<policy>.csv`). A policy that did
not settle (`welch`) or could not be calibrated gives a non-zero exit code.

`make` is not installed on Windows by default; run the commands from the `Makefile` directly, or
override the interpreter: `make PY=.venv/python.exe test`.

## Repository layout

```
├── README.md                    # installation, usage, formula → function map
├── AGENTS.md                    # instructions for coding agents (CLAUDE.md points here)
├── Makefile                     # make run / test / welch / experiment / figures
├── pyproject.toml
├── src/                         # the package, imported as `src`
│   ├── config.py                # dataclasses with Table 3.1 and sections 3.4–3.5 parameters
│   ├── scenarios.py             # factor levels X2, X3 → modified copy of config (spread_tri, scenario)
│   ├── rng.py                   # separate random stream per input process (CRN)
│   ├── inputs/
│   │   ├── calendar.py          # day → month, s_m(k), scaling κ (3.2)
│   │   ├── demand.py            # NB via Gamma–Poisson (3.3)
│   │   ├── leadtime.py          # U, inverse Tri, customs mixture, L_c, L_r (3.4), Table 3.1
│   │   ├── paths.py             # InputPaths: all inputs drawn before the run (CRN)
│   │   └── check.py             # sample check vs theory (tests, `check-inputs`)
│   ├── forecast/
│   │   ├── holt_winters.py      # (Д2.1)–(Д2.5): level, trend, season, MAD
│   │   └── tune.py              # choice of a, b, g (minimum one-step MSE on pilot replications)
│   ├── policies/
│   │   ├── base.py              # abstract Policy
│   │   ├── order_mean.py        # temporary "order the mean" policy (test fixture)
│   │   ├── push.py              # s, S (3.7)–(3.9), proportional allocation (3.10)
│   │   └── pull.py              # static buffer B (3.11), q (3.12), allocation (3.13)
│   ├── model/
│   │   ├── phases.py            # intra-day phase offsets: ARRIVAL=0.0 … RECORD=0.9
│   │   ├── nodes.py             # Warehouse, CentralWarehouse: on_hand, in_transit, IP
│   │   ├── processes.py         # SimPy processes: demand, control, order, allocate, record, arrivals
│   │   ├── network.py           # build_network(env, cfg, policy, paths), initial state
│   │   └── invariants.py        # balance checks (Д2.6)–(Д2.7)
│   ├── stats/
│   │   ├── collector.py         # counters and integrals, reset at T_w
│   │   ├── metrics.py           # β, β_i, Ī, Ī_tr (3.14)–(3.15), section 3.6 → Result
│   │   └── recorder.py          # CSV daily_state / orders (off in mass runs)
│   ├── run.py                   # simulate(...) -> Network, run_replication(...) -> Result
│   ├── experiment/
│   │   ├── policies.py          # registry push / pull, θ = k / f, `with_theta`, `make_policy`
│   │   ├── replications.py      # n replications, multiprocessing, confidence intervals
│   │   ├── calibrate.py         # bisection on k or f for β* = 0.95 (3.16), saved calibrations
│   │   ├── doe.py               # 2³ design, runs with re-calibration, Cochran/Student/Fisher, ANOVA (chapter 6)
│   │   └── welch.py             # pilot runs, moving average, warm-up length (section 4.5)
│   ├── plots.py                 # figures for chapters 4–6 as PNG (Ukrainian), `python -m src.plots`
│   └── cli.py                   # python -m src check-inputs|tune-hw|welch|calibrate|run|verify|doe
├── tests/                       # = chapter 5 of the report
│   ├── TEST_PLAN.md             # verification plan: every check, tolerance, test, status
│   ├── test_generators.py       # means, σ, K-S for the distributions
│   ├── test_deterministic.py    # constant demand and delivery → hand-computed trajectory
│   ├── test_invariants.py       # marker balance on random runs
│   ├── test_allocation.py       # CW shortage for (3.10) and (3.13)
│   └── test_limits.py           # limits: huge buffer → β→1, zero buffer → β→0
├── docs/                        # chapter 4 material for the report (Ukrainian): table Д3.1, Mermaid diagrams 4.1–4.2
├── outputs/                     # CSV and results (git-ignored)
└── figures/                     # finished figures for the report
```

Files appear as the corresponding step of the plan is implemented (see *Status*).

## Intra-day order of events

All events of one day run in a fixed order, so a run is fully determined by its seeds
(report table 2.2, section 3.1). Phase offsets are added to the integer day in SimPy time:

| Phase | Offset | Events |
|---|---|---|
| `ARRIVAL` | 0.0 | shipments reach the CW and the regions |
| `DEMAND` | 0.1 | daily demand, sales, lost sales |
| `CONTROL` | 0.2 | forecast / s,S update (push); nothing for pull (static buffer) |
| `ORDER` | 0.3 | inventory review, order quantity q |
| `ALLOCATE` | 0.4 | CW allocation x_i and dispatch to regions |
| `RECORD` | 0.9 | end-of-day snapshot for the statistics |

Goods that arrive on day k can be sold on day k; an order placed on day k arrives no earlier than
day k+1. Continuous lead times are rounded **up** to whole days.

## Formula → function map

Filled in as each formula is implemented (⬜ planned, ✅ done). Keep this table current.

| Formulas | Quantity | Module | Function / class | |
|---|---|---|---|---|
| Table 3.1, sections 3.4–3.5 | input and policy parameters | `config.py` | `Config`, `DemandParams`, `LeadTimeParams`, `DeliveryParams`, `PushParams`, `PullParams`, `HorizonParams`, `InitialStateParams` | ✅ |
| §3.2 | E[L_c] | `config.py` | `LeadTimeParams.mean_L_c` | ✅ |
| §3.5 | T_rep,i, T_rep,CW | `config.py` | `Config.T_rep_region`, `Config.T_rep_cw` | ✅ |
| (3.2) | μ_i(k), scaled s_m(κ) | `inputs/calendar.py` | `mu_path`, `scaled_indices`, `month_of_day` | ✅ |
| (3.3) | NB demand via Gamma–Poisson | `inputs/demand.py` | `nb_params`, `sample_demand`, `demand_path` | ✅ |
| (3.4) | L_c as a sum of stages (rounded up as a sum) | `inputs/leadtime.py` | `sample_Lc`, `sample_Lc_components` | ✅ |
| §3.2 | inverse Tri, uniform | `inputs/leadtime.py` | `tri_inv`, `uniform` | ✅ |
| §3.2 | customs mixture | `inputs/leadtime.py` | `customs` | ✅ |
| §3.2 | E[L_c], σ[L_c] analytically | `inputs/leadtime.py` | `Lc_moments` (mean = `LeadTimeParams.mean_L_c`) | ✅ |
| §3.2 | L_r,i | `inputs/leadtime.py` | `sample_Lr` | ✅ |
| — | input trajectories for the whole horizon (CRN); 0-based days, `Lc[j]` for the review on day `j·R_c` | `inputs/paths.py` | `InputPaths`, `build_inputs` | ✅ |
| (3.5) | inventory position of a region / the CW | `model/nodes.py` | `Warehouse.IP`, `CentralWarehouse.IP` | ✅ |
| (3.6) | allocation constraints | `model/invariants.py` | `check_allocation` | ✅ |
| (Д2.6)–(Д2.7) | balance invariants | `model/invariants.py` | `check_daily` | ✅ |
| — | sales, lost sales, shipments, arrivals (Tables 3.2–3.3, priorities) | `model/processes.py`, `model/network.py` | `demand`, `order`, `allocate`, `deliver`, `build_network` | ✅ |
| — | temporary "order the mean" policy (test fixture) | `policies/order_mean.py` | `OrderMean` | ✅ |
| (Д2.1)–(Д2.5) | Holt–Winters, MAD, σ_w | `forecast/holt_winters.py` | `HoltWinters.update`, `.forecast`, `.sigma_w`, `.from_config`, `initial_season` | ✅ |
| — | choice of a, b, g (section 3.4: minimum mean squared forecast error) | `forecast/tune.py` | `tune_hw`, `weekly_series`, `mean_squared_error`; `TuneParams` in `config.py` | ✅ |
| (3.7) D̂(H) | forecast demand over H days | `forecast/holt_winters.py` | `HoltWinters.demand` (s, S themselves: `push.py`) | ✅ |
| (3.7)–(3.8) | s, S (integers) | `policies/push.py` | `reorder_levels` | ✅ |
| (3.9) | order quantity q = S − IP if IP < s | `policies/push.py` | `Push.order_qty` | ✅ |
| (3.10) | proportional allocation, rounded down | `policies/base.py`, `policies/push.py` | `proportional_floor`, `Push.allocate` | ✅ |
| — | weekly forecast update from sales / regional orders (event 7) | `policies/push.py` | `Push.control_update` | ✅ |
| (3.11) | B = ⌈f·d_max·T_rep⌉ (section 3.5), d_max over a T_rep window | `policies/pull.py` | `d_max`, `buffer_size`, `Pull.init_node` | ✅ |
| (3.12) | order quantity q = max(0, B − IP) | `policies/pull.py` | `Pull.order_qty` | ✅ |
| (3.13) | allocation by buffer penetration | `policies/pull.py` | `Pull.allocate` | ✅ |
| (3.14)–(3.15), section 3.6 | β, β_i, Ī, Ī_tr | `stats/metrics.py` | `compute` → `Result` (counters in `stats/collector.py`) | ✅ |
| (section 5.4) | Little's law for the in-transit stock | `experiment/verify.py` | `Verifier.little_table` | ✅ |
| (5.1)–(6.3) | number of replications, confidence interval | `experiment/verify.py`, `experiment/replications.py` | `Verifier.replications_table`, `summarize` | ✅ |
| (3.16) | calibration β(θ) = β\* by bisection, CRN, n replications | `experiment/calibrate.py` | `calibrate`, `evaluate`, `bisect_smallest`, `build_paths`; `CalibrationParams` in `config.py`; `save_calibrations`, `load_calibrations`, `apply_calibrations` | ✅ |
| — | factor levels X2 (spread of L_sea, same mean) and X3 (κ) | `scenarios.py` | `spread_tri`, `factor_values`, `scenario`; `DoeParams` in `config.py` | ✅ |
| (6.3)–(6.5) | 2³ design, regression coefficients, Cochran, Student, Fisher, ANOVA | `experiment/doe.py` | `design_matrix`, `effect_columns`, `run_doe`, `analyse`, `cochran_critical`, `Analysis.policy_difference` | ✅ |
| — | daily trace of a run (opt-in, no effect on results) | `stats/recorder.py` | `Recorder`; `Policy.snapshot` (pull: B) | ✅ |
| — | replications, t confidence intervals, workers | `experiment/replications.py` | `run_replications`, `Sample.summary`, `summarize`, `daily_network_on_hand` | ✅ |
| section 1.2 | warm-up length by Welch's procedure | `experiment/welch.py` | `welch`, `moving_average`, `settling_day`, `recommended_warmup`; `WelchParams` in `config.py` | ✅ |
| — | command line | `cli.py` | `tune-hw`, `welch`, `calibrate`, `run` (`check-inputs`) | ✅ |
| — | chapter 4 figures (Ukrainian) | `plots.py` | `plot_welch`, `plot_calibration`, `plot_run`, `make_figures` | ✅ |

## Reproducibility

* Generator: NumPy `PCG64`; every input process (demand of each region, each lead-time stage) has
  its own independent stream spawned from one seed (`rng.py`).
* **Common random numbers:** within a replication both policies see the same demand and delivery
  trajectories, so differences are due to the policy only.
* Mass runs do not write per-day CSV (`recorder.py` is opt-in); results go to `outputs/`.

## Status

Implementation order (matches the weekly plan):

1. [x] `config` → `rng` → `inputs/*` + `test_generators` (+ `check-inputs` command)
2. [x] `model/` + `stats/` with a temporary "order the mean" policy → `test_invariants`
3. [x] `forecast` + `push`, then `pull`
4. [x] `cli`, `welch`, `recorder` (+ `replications`, plots)
5. [x] chapter 5: `experiment/cases.py`, `experiment/verify.py`, command `verify`, `tests/test_limits.py`,
   `tests/test_verify.py`; invariant-check counters in `Network`
6. [x] chapter 6: `scenarios.py`, `experiment/doe.py`, command `doe`, figure 6.1, `tests/test_doe.py`

Done so far: `config.py` (parameters), the `Policy` interface (`policies/base.py`), project scaffold,
step 1: `rng.py`, `inputs/` (calendar, demand, leadtime, paths, check), `tests/test_generators.py`,
`cli.py` with `check-inputs`. Step 2: `model/` (phases, nodes, processes, network, invariants),
`stats/` (collector, metrics), `policies/order_mean.py`, `run.py`, `tests/test_deterministic.py`,
`tests/test_invariants.py`. Step 3: `forecast/holt_winters.py`, `policies/push.py`,
`policies/pull.py`, `tests/test_forecast.py`, `tests/test_push.py`,
`tests/test_pull.py`, `tests/test_allocation.py`. Step 4 (started): `experiment/calibrate.py`,
`tests/test_calibrate.py`, `forecast/tune.py`, `tests/test_tune.py`. Step 4 (chapter 4 tooling):
`stats/recorder.py`, `experiment/replications.py`, `experiment/welch.py`, `experiment/policies.py`, the
CLI commands `tune-hw`, `welch`, `calibrate`, `run`, the figures in `plots.py`, and `tests/test_recorder.py`,
`test_replications.py`, `test_welch.py`, `test_cli.py`.

Welch's procedure (`experiment/welch.py`, `WelchParams`): `n_rep = 10` pilot replications (streams 2000 …)
of each policy at k = 0, f = 1 (report section 4.5); output series = daily on-hand stock of the whole network; centred moving average
of width 365 days; the warm-up ends where the smoothed curve stays within ±10 % of the mean of its second
half (10 % is above the slow noise of the 10-replication mean, which is about ±7 % for push). The result is a
suggestion: `HorizonParams.T_w` stays 365. The reported day is the *centre* of the averaging window; the
first 182 days use a shortened symmetric window and the last 182 days are not smoothed (section 4.5).

Holt–Winters start and timing (report section 3.4; `forecast/holt_winters.py` docstring): initial MAD_0 = 0;
a week belongs to the month of its middle day (observed week w = days 7w+1 … 7w+7); the initial seasonal
coefficients are the κ-scaled indices (3.2), not the raw s_m (identical at κ = 1). The recursion raises
`ForecastError` if the level becomes non-positive ((Д2.3) divides by it). a, b, g come from the tuning
below; `Push(cfg)` refuses to run while a, b, g or k is `None` (k is calibrated, `None` by default).

Push rules (report sections 3.4 and 5.3; `policies/push.py` docstring): the weekly update runs on days d = 7, 14, … in the CONTROL
phase, after that day's sales, so the observed week is days d−6 … d; the CW forecasts the *requested*
regional orders q_i of the week (not the shipments); s and S are rounded separately; L̄ = E[L_c] ≈ 110.4
although orders arrive after ⌈L_c⌉ (≈ 110.9 days on average; section 3.4 states the half-day gap is absorbed
by the calibration of k); no clamping at 0.

Pull rules (report section 3.5; `policies/pull.py` docstring): every buffer is static, B = ⌈f·d_max·T_rep⌉;
d_max (3.11) for a fractional T_rep gives the last day of the window the weight T_rep − ⌊T_rep⌋ and treats the
year as periodic; f > 0 may be below 1 (d_max is the peak-window demand); the allocation (3.13) ranks regions by
(B − IP)/B (inventory position), ties go to the lower region index.
**DBM removed (30.11).** With Dynamic Buffer Management the "too much green" rule drove every buffer to the floor
B_min = ⌈d_max·T_rep⌉ whatever f was, so β(f) was flat and not monotone (0.989–0.998) and (3.16) ended at the
boundary f\* = 1 with β ≈ 0.989 ≠ β\* (the policies were not compared at equal service). Mean demand has no
trend, so DBM had nothing to adapt to; the static buffer is its steady-state equivalent (report section 2.6).
Now β(f) and Ī(f) increase strictly (figure 5.1), f\* ≈ 0.92, and Welch settles pull at f = 1 on day ≈ 211.

Holt–Winters tuning (`forecast/tune.py`, command `tune-hw`):
a, b, g minimise the mean squared one-step error of the weekly regional demand (same week alignment as push)
over the whole horizon of `TuneParams.n_rep = 5` **pilot** replications (streams 1000 …, disjoint from the
experiment replications); log grid then L-BFGS-B, deterministic. This is the procedure of report section 4.5 (the earlier wording "over the
transition year" was corrected): one year cannot identify g, because the seasonal coefficients of year 1 are first used in
year 2 (the error is exactly flat in g, `test_error_is_flat_in_g_within_the_first_year`). Demand paths are used
instead of sales (policy-independent, no circularity); the CW uses the same constants. Result: a = b = 0.001
(on the lower bound: the simulated demand is stationary around known indices, so a slow forecast wins) and
g = 0.048, stored as the defaults of `PushParams` (a test re-runs the tuning and compares).

Calibration (`experiment/calibrate.py`, command `calibrate`):
bisection on k ∈ [−1.5, 6] (push) or f ∈ [0.5, 4] (pull) for β\* = 0.95, same input paths for every iteration and
both policies, β and Ī averaged over n replications (`CalibrationParams.n_rep = 10`; (5.1)
requires at most 9, report section 5.5). θ\* is the feasible end of the final bracket. If β\* is already reached at the lower end of the
range the result has status `LOWER_BOUND` and is reported as such, never extrapolated. **Push:** with the
tuned a, b, g, β ≈ 0.98 at k = 0, so the root of (3.16) is a *negative* safety factor, k\* ≈ −0.39 (10
replications: β = 0.9502, Ī ≈ 15 500); a negative k means s below the expected demand over L + R (report section 3.6,
allowed down to −1.5; below ≈ −2 the CW forecast of regional orders breaks with `ForecastError`). **Pull:** f\* ≈ 0.921 (10 replications: β = 0.9502, Ī ≈ 10 200).

Factorial experiment (`experiment/doe.py`, command `doe`, report chapter 6): full 2³ design in the standard
(Yates) order, x1 = −1 push / +1 pull. In each (X2, X3) point both policies are calibrated to β\* on replications
0 … 9 (common paths), and Ī at θ\* is estimated on replications 4000 … 4009 (`DoeParams.rep_offset`), again common
to both policies. X2 scales the triangular sea transit around its mean (`spread_tri`), so E[L_c] = 110.4 d at both
levels and σ[L_c] = 5.4 / 9.7 d (7.3 at the base); push takes the new σ into s and S through (3.8),
the pull buffer (section 3.5) does not depend on σ. Processing: Cochran → coefficients → Student (α = 0.05) → Fisher for the reduced model (the saturated
model has no degrees of freedom left) → ANOVA, with SS_j = N·n·b_j². Result (n = 10, ≈ 1 min with 2 workers):
variances homogeneous (G = 0.21 < 0.29); significant b0 = 13 367, b1 = −2 601, b2 = 1 135, b3 = 1 081,
b13 = 746; the reduced model is adequate (F = 0.66 < 2.73); pull needs 6.7 thousand units less stock at κ = 0.5
and 3.7 thousand at κ = 1.5, independent of X2. On the evaluation replications push reaches β = 0.946–0.949
(calibrated 0.950); raising push to exactly 0.95 would add at most ≈ 320 units, so the comparison slightly
favours push.

Model entry points: `run.simulate(cfg, policy, rep, paths, check)` returns the finished network,
`run.run_replication(...)` the `Result` (β, β_i, Ī, Ī_tr, lost demand, order counts over days
T_w+1 … T). Pass the same `paths` (`build_inputs`) to both policies of a replication for CRN.
`build_network(env, cfg, policy, paths)` takes the prebuilt `InputPaths` instead of the streams.
Balance invariants (3.6), (Д2.6)–(Д2.7) are checked every day while the model runs (`check=True`).

Initial state (report section 4.5, `InitialStateParams` in `config.py`): regions start with 14 days of the
first month's mean demand, I_0,i = (3696, 3671, 1959, 1676); the CW with 14 days of network demand,
I_0,CW = 11 002; nothing in transit to the regions; the initial CW pipeline (`init_residual`) holds the batches
ordered on days −7, −14, …, each R_c·Σμ_i(1) = 5501 units, arriving ⌈L_c⌉ days after the order.

Input design: demand and lead times are generated for the whole horizon before the SimPy run
(`InputPaths`); the model reads L_c by the CW review number and D, L_r by the day, so push and
pull get identical inputs even though they order at different times. The indexing contract (0-based
days, `Lc[j]` for the CW review on day `j·R_c`, `R_c` from `Config.R_c`) is fixed in the docstring of
`inputs/paths.py` for step 2.

## Language

Code, identifiers, comments, docstrings, commit messages and project documentation are in
**English**. Anything that goes into the coursework report (figure titles and axis labels, generated
tables, explanatory text for the report) is in **Ukrainian**.
