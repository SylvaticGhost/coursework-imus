# push vs pull inventory policies in an international supply chain

Discrete-event simulation (Python + SimPy) for coursework **No. 21**, *"Development of a simulation
model: inventory management in international-trade supply chains"* (Simulation Modeling of Control
Systems, NTUU "Igor Sikorsky Kyiv Polytechnic Institute", 2026).

Topic, plan and the written chapters (problem statement, review, conceptual model, formalization)
live in the planning document:
<https://docs.google.com/document/d/1xho8qVYtzPs6NPwA7X37RPWqFiuil61P6LwbMLWpEk4/edit>.
The document is the source of truth for every formula, table and parameter; this repository
implements it. Formula numbers such as (4.22) refer to that document.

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
  proportionally to the regional orders (4.25).
* **pull** — Theory of Constraints: daily replenishment of regions up to buffer B, weekly for the CW
  (R_c = 7 d), initial buffer B₀ = d_max · T_rep · **f**, Dynamic Buffer Management (±⅓ buffer by
  red/green zone rules), CW stock shared by buffer penetration (4.31).

**Criteria** (over days T_w+1 … T): fill rate **β** (4.32) and mean on-hand inventory **Ī** of the
network (4.33); in-transit inventory Ī_tr (4.34) is reported separately. The policies are compared
at **equal service level**: k and f are calibrated by bisection so that β = β\* = 0.95 (4.35), then
Ī is the response of a 2⁴ factorial experiment:

| Factor | Meaning |
|---|---|
| X1 | policy (push / pull) |
| X2 | sea lead-time variability (high level: route around Africa, +10–14 days) |
| X3 | seasonality amplitude κ (4.3) |
| X4 | number of regions N or mean CW lead time |

The model is formalized as a stochastic timed Petri net with priorities, inhibitor arcs and
marking-dependent arc multiplicities (4.1)–(4.16); the balance invariants (4.15)–(4.16) are checked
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
| `make run` | one replication of a policy (`python -m src run`) |
| `make test` | all tests (`pytest`); the checks are specified in [tests/TEST_PLAN.md](tests/TEST_PLAN.md) |
| `python -m src check-inputs` | input generators vs theory → `outputs/inputs_check.csv`, histograms in `figures/inputs_*.png` |
| `make welch` | pilot runs and annual moving average → warm-up length |
| `make tune-hw` | Holt–Winters a, b, g on the warm-up year |
| `make experiment` | calibrate k, f to β\* = 0.95, then the 2⁴ design + ANOVA/regression |
| `make figures` | report figures into `figures/` |

`make` is not installed on Windows by default; run the commands from the `Makefile` directly, or
override the interpreter: `make PY=.venv/python.exe test`.

## Repository layout

```
├── README.md                    # installation, usage, formula → function map
├── AGENTS.md                    # instructions for coding agents (CLAUDE.md points here)
├── Makefile                     # make run / test / welch / experiment / figures
├── pyproject.toml
├── src/                         # the package, imported as `src`
│   ├── config.py                # dataclasses with Tables 4.1 and 4.4 parameters
│   ├── scenarios.py             # factor levels X1–X4 → modified copy of config
│   ├── rng.py                   # separate random stream per input process (CRN)
│   ├── inputs/
│   │   ├── calendar.py          # day → month, s_m(k), scaling κ (4.2)–(4.3)
│   │   ├── demand.py            # NB via Gamma–Poisson (4.4)–(4.5)
│   │   ├── leadtime.py          # U, inverse Tri, customs mixture, L_c, L_r (4.6)–(4.11)
│   │   ├── paths.py             # InputPaths: all inputs drawn before the run (CRN)
│   │   └── check.py             # sample check vs theory (tests, `check-inputs`)
│   ├── forecast/
│   │   └── holt_winters.py      # (4.17)–(4.21): level, trend, season, MAD
│   ├── policies/
│   │   ├── base.py              # abstract Policy
│   │   ├── order_mean.py        # temporary "order the mean" policy (test fixture)
│   │   ├── push.py              # s, S (4.22)–(4.24), proportional allocation (4.25)
│   │   ├── pull.py              # B0 (4.26)–(4.27), q (4.28), allocation (4.31)
│   │   └── dbm.py               # zones (4.29), counters, rule (4.30)
│   ├── model/
│   │   ├── phases.py            # intra-day phase offsets: ARRIVAL=0.0 … RECORD=0.9
│   │   ├── nodes.py             # Warehouse, CentralWarehouse: on_hand, in_transit, IP
│   │   ├── processes.py         # SimPy processes: demand, control, order, allocate, record, arrivals
│   │   ├── network.py           # build_network(env, cfg, policy, paths), initial state
│   │   └── invariants.py        # balance checks (4.15)–(4.16)
│   ├── stats/
│   │   ├── collector.py         # counters and integrals, reset at T_w
│   │   ├── metrics.py           # β, β_i, Ī, Ī_tr (4.32)–(4.34) → Result
│   │   └── recorder.py          # CSV daily_state / orders (off in mass runs)
│   ├── run.py                   # simulate(...) -> Network, run_replication(...) -> Result
│   ├── experiment/
│   │   ├── replications.py      # n replications, multiprocessing, confidence intervals
│   │   ├── calibrate.py         # bisection on k or f for β* = 0.95 (4.35)
│   │   ├── doe.py               # 2⁴ matrix, ANOVA, regression (chapter 7)
│   │   └── welch.py             # pilot runs, annual moving average (section 5.6)
│   ├── plots.py                 # figures 5.6–5.7, 6.x, 7.x as PNG/SVG
│   └── cli.py                   # python -m src check-inputs|run|welch|tune-hw|calibrate|doe
├── tests/                       # = chapter 6 of the report
│   ├── TEST_PLAN.md             # verification plan: every check, tolerance, test, status
│   ├── test_generators.py       # means, σ, K-S for the distributions
│   ├── test_deterministic.py    # constant demand and delivery → hand-computed trajectory
│   ├── test_invariants.py       # marker balance on random runs
│   ├── test_allocation.py       # CW shortage for (4.25) and (4.31)
│   └── test_limits.py           # limits: huge buffer → β→1, zero buffer → β→0
├── outputs/                     # CSV and results (git-ignored)
└── figures/                     # finished figures for the report
```

Files appear as the corresponding step of the plan is implemented (see *Status*).

## Intra-day order of events

All events of one day run in a fixed order, so a run is fully determined by its seeds
(report table 3.2, section 4.1). Phase offsets are added to the integer day in SimPy time:

| Phase | Offset | Events |
|---|---|---|
| `ARRIVAL` | 0.0 | shipments reach the CW and the regions |
| `DEMAND` | 0.1 | daily demand, sales, lost sales |
| `CONTROL` | 0.2 | forecast / s,S update (push) or DBM buffer review (pull) |
| `ORDER` | 0.3 | inventory review, order quantity q |
| `ALLOCATE` | 0.4 | CW allocation x_i and dispatch to regions |
| `RECORD` | 0.9 | end-of-day snapshot for the statistics |

Goods that arrive on day k can be sold on day k; an order placed on day k arrives no earlier than
day k+1. Continuous lead times are rounded **up** to whole days.

## Formula → function map

Filled in as each formula is implemented (⬜ planned, ✅ done). Keep this table current.

| Formulas | Quantity | Module | Function / class | |
|---|---|---|---|---|
| Tables 4.1, 4.4 | input and policy parameters | `config.py` | `Config`, `DemandParams`, `LeadTimeParams`, `DeliveryParams`, `PushParams`, `PullParams`, `HorizonParams`, `InitialStateParams` (provisional) | ✅ |
| (4.10) | E[L_c] | `config.py` | `LeadTimeParams.mean_L_c` | ✅ |
| (4.26) | T_rep,i, T_rep,CW | `config.py` | `Config.T_rep_region`, `Config.T_rep_cw` | ✅ |
| (4.30) | window W_i, W_CW | `config.py` | `Config.W_region`, `Config.W_cw` | ✅ |
| (4.2)–(4.3) | μ_i(k), scaled s_m(κ) | `inputs/calendar.py` | `mu_path`, `scaled_indices`, `month_of_day` | ✅ |
| (4.4)–(4.5) | NB demand via Gamma–Poisson | `inputs/demand.py` | `nb_params`, `sample_demand`, `demand_path` | ✅ |
| (4.6) | L_c as a sum of stages (rounded up as a sum) | `inputs/leadtime.py` | `sample_Lc`, `sample_Lc_components` | ✅ |
| (4.7)–(4.8) | inverse Tri, uniform | `inputs/leadtime.py` | `tri_inv`, `uniform` | ✅ |
| (4.9) | customs mixture | `inputs/leadtime.py` | `customs` | ✅ |
| (4.10) | E[L_c], σ[L_c] analytically | `inputs/leadtime.py` | `Lc_moments` (mean = `LeadTimeParams.mean_L_c`) | ✅ |
| (4.11) | L_r,i | `inputs/leadtime.py` | `sample_Lr` | ✅ |
| — | input trajectories for the whole horizon (CRN); 0-based days, `Lc[j]` for the review on day `j·R_c` | `inputs/paths.py` | `InputPaths`, `build_inputs` | ✅ |
| (4.12)–(4.13) | inventory position of a region / the CW | `model/nodes.py` | `Warehouse.IP`, `CentralWarehouse.IP` | ✅ |
| (4.14) | allocation constraints | `model/invariants.py` | `check_allocation` | ✅ |
| (4.15)–(4.16) | balance invariants | `model/invariants.py` | `check_daily` | ✅ |
| — | sales, lost sales, shipments, arrivals (Tables 4.2–4.3, priorities) | `model/processes.py`, `model/network.py` | `demand`, `order`, `allocate`, `deliver`, `build_network` | ✅ |
| — | temporary "order the mean" policy (test fixture) | `policies/order_mean.py` | `OrderMean` | ✅ |
| (4.17)–(4.21) | Holt–Winters, MAD, σ_w | `forecast/holt_winters.py` | `HoltWinters.update`, `.forecast`, `.sigma_w`, `.from_config`, `initial_season` | ✅ |
| (4.22) D̂(H) | forecast demand over H days | `forecast/holt_winters.py` | `HoltWinters.demand` (s, S themselves: `push.py`) | ✅ |
| (4.22)–(4.23) | s, S (integers) | `policies/push.py` | `reorder_levels` | ✅ |
| (4.24) | order quantity q = S − IP if IP < s | `policies/push.py` | `Push.order_qty` | ✅ |
| (4.25) | proportional allocation, rounded down | `policies/base.py`, `policies/push.py` | `proportional_floor`, `Push.allocate` | ✅ |
| — | weekly forecast update from sales / regional orders (event 7) | `policies/push.py` | `Push.control_update` | ✅ |
| (4.26)–(4.27) | B₀ = ⌈f·d_max·T_rep⌉ (2.3), B_min, d_max over a T_rep window | `policies/pull.py` | `d_max`, `buffer_sizes`, `Pull.init_node` | ✅ |
| (4.28) | order quantity q = max(0, B − IP) | `policies/pull.py` | `Pull.order_qty` | ✅ |
| (4.29) | zones (green / yellow / red) | `policies/dbm.py` | `BufferManager.zone`, `Zone` | ✅ |
| (4.30) | "too much red / green" rule, cool-down | `policies/dbm.py` | `BufferManager.update` (called by `Pull.control_update`) | ✅ |
| (4.31) | allocation by buffer penetration | `policies/pull.py` | `Pull.allocate` | ✅ |
| (4.32)–(4.34) | β, β_i, Ī, Ī_tr | `stats/metrics.py` | `compute` → `Result` (counters in `stats/collector.py`) | ✅ |
| (4.35) | calibration β(θ) = β\* | `experiment/calibrate.py` | | ⬜ |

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
3. [x] `forecast` + `push`, then `dbm` + `pull`
4. [ ] `cli`, `welch`, `recorder`

Done so far: `config.py` (parameters), the `Policy` interface (`policies/base.py`), project scaffold,
step 1: `rng.py`, `inputs/` (calendar, demand, leadtime, paths, check), `tests/test_generators.py`,
`cli.py` with `check-inputs`. Step 2: `model/` (phases, nodes, processes, network, invariants),
`stats/` (collector, metrics), `policies/order_mean.py`, `run.py`, `tests/test_deterministic.py`,
`tests/test_invariants.py`. Step 3: `forecast/holt_winters.py`, `policies/push.py`, `policies/dbm.py`,
`policies/pull.py`, `tests/test_forecast.py`, `tests/test_push.py`, `tests/test_dbm.py`,
`tests/test_pull.py`, `tests/test_allocation.py`.

Holt–Winters assumptions (the report is silent; `forecast/holt_winters.py` docstring): initial MAD_0 = 0;
a week belongs to the month of its middle day (observed week w = days 7w+1 … 7w+7); the initial seasonal
coefficients are the κ-scaled indices (4.3), not the raw s_m (identical at κ = 1). The recursion raises
`ForecastError` if the level becomes non-positive ((4.19) divides by it). a, b, g stay `None` until
`tune-hw` (step 4); `Push(cfg)` refuses to run while a, b, g or k is `None`.

Push assumptions (`policies/push.py` docstring): the weekly update runs on days d = 7, 14, … in the CONTROL
phase, after that day's sales, so the observed week is days d−6 … d; the CW forecasts the *requested*
regional orders q_i of the week (not the shipments); s and S are rounded separately; L̄ = E[L_c] ≈ 110.4 as
in the report although orders arrive after ⌈L_c⌉ (≈ 110.9 days on average); no clamping at 0.

Pull assumptions (`policies/pull.py`, `policies/dbm.py` docstrings): the zone (4.29) uses the stock on hand,
the allocation (4.31) ranks regions by (B − IP)/B (inventory position), as the two passages are written;
d_max (4.27) for a fractional T_rep gives the last day of the window the weight T_rep − ⌊T_rep⌋ and treats
the year as periodic; B_0 = ⌈f·d_max·T_rep⌉, B_min = ⌈d_max·T_rep⌉ (no f), f ≥ 1 is enforced; the DBM
counters keep counting during the W-day cool-down (only the change is suppressed); allocation ties go to
the lower region index; the CW zone is evaluated every day although the CW orders weekly.
**Open issue (report vs. behaviour):** with zones by on-hand stock the CW buffer ratchets up. About 90 % of
B_CW is in transit (T_rep,CW ≈ 117 d, mostly sea freight), so on-hand stock sits in the red zone and
"too much red" fires every W_CW = 118 days until B_CW ≈ 275 000 (2.4× B_0) within the first year. Result at
f = 1…1.6: β ≈ 0.9998 and Ī ≈ 150–170 k, almost independent of f, so β\* = 0.95 has no root for f ≥ 1 and
(4.35) cannot be solved. With zones by inventory position the CW buffer stays at B_0, but β ≈ 0.985
(25 000 lost units) and f has little effect either. To be decided with the report author before `calibrate`.

Model entry points: `run.simulate(cfg, policy, rep, paths, check)` returns the finished network,
`run.run_replication(...)` the `Result` (β, β_i, Ī, Ī_tr, lost demand, order counts over days
T_w+1 … T). Pass the same `paths` (`build_inputs`) to both policies of a replication for CRN.
`build_network(env, cfg, policy, paths)` takes the prebuilt `InputPaths` instead of the streams.
Balance invariants (4.14)–(4.16) are checked every day while the model runs (`check=True`).

Initial state (**provisional assumption**, `InitialStateParams` in `config.py`): the report only calls
it "conditional" and defers the values to chapter 5. Regions start with 14 days of mean demand, the CW
with 14 days of network demand, nothing in transit to the regions, and every batch of the initial CW
pipeline (`init_residual`) is R_c·Σμ_i(0) units. Revisit when chapter 5 fixes the initial state.

Input design: demand and lead times are generated for the whole horizon before the SimPy run
(`InputPaths`); the model reads L_c by the CW review number and D, L_r by the day, so push and
pull get identical inputs even though they order at different times. The indexing contract (0-based
days, `Lc[j]` for the CW review on day `j·R_c`, `R_c` from `Config.R_c`) is fixed in the docstring of
`inputs/paths.py` for step 2. The initial CW pipeline
(`init_residual`) is a provisional assumption until section 5 fixes the initial state.

## Language

Code, identifiers, comments, docstrings, commit messages and project documentation are in
**English**. Anything that goes into the coursework report (figure titles and axis labels, generated
tables, explanatory text for the report) is in **Ukrainian**.
