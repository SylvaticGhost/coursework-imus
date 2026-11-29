# Test plan

Verification plan for the simulation model (report chapter 6). Each row is one check: what is
verified, the expected result, the test that implements it and its status. Keep this file in sync
with `tests/`: when a test is added, renamed or its tolerance changes, update the row in the same
change. Formula numbers refer to the planning document (see `README.md`).

Status: ✅ implemented and passing · 🟡 implemented, depends on a provisional assumption · ⬜ planned

Run all tests with `make test` (`python -m pytest`). The same input checks, as a table for the
report, are produced by `python -m src check-inputs`.

## Conventions

* **Means and variances:** the tolerance is a standard error, `|x̄ − E| < z·σ/√n` with `z = 4`
  (variances: the analogous standard-error bound). **Goodness of fit** (K-S for continuous,
  χ² for discrete laws): `p > 0.001` at `n = 10⁵`. All three constants are in `CheckParams`
  (`config.py`: `n_samples`, `z_tol`, `alpha`); tests read them from there.
* **Determinism:** seeds are fixed (`base_seed` from `RandomParams`, replication index `rep`), so
  tests never flake. A failing test is a real defect or a changed model, not bad luck.
* **Reference laws** come from `scipy.stats` (`triang`, `uniform`, `nbinom`), never from the code
  under test.
* **No magic numbers in tests either:** parameters come from `DEFAULT`; the numeric anchors below
  are the values the report states (4.10).

Numeric anchors: E[L_c] ≈ 110.4 d, σ[L_c] ≈ 7.31 d, L_c ∈ [90; 149]; customs E ≈ 2.54 d,
D ≈ 2.03, max ≤ 18 d, inspection share ≈ 0.03; NB demand CV ≈ 0.3.

## `tests/test_generators.py` — input generators (step 1)

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | `tri_inv` for Tri(28; 35; 55), Tri(1; 2; 4), Tri(1; 6; 14) and the edge cases m = a, m = b | K-S against `scipy.stats.triang`; support respected; finite at u = 0 and u → 1 | `test_tri_inv_matches_scipy`, `test_tri_inv_edge_values` | ✅ |
| 2 | `uniform` for U(60; 75) | K-S against `scipy.stats.uniform`; values within [60; 75] | `test_uniform_production` | ✅ |
| 3 | Customs mixture (4.9) | E ≈ 2.54, D ≈ 2.03, max ≤ 18, inspection share ≈ 0.03 | `test_customs_mixture` | ✅ |
| 4 | L_c before rounding (4.6), (4.10) | E ≈ 110.4, σ ≈ 7.31 (= `Lc_moments`), range [90; 149] (= `Lc_bounds`) | `test_Lc_before_rounding` | ✅ |
| 5 | Negative binomial (4.4)–(4.5) at μ ∈ {113; 300; 381} (lowest, base and highest μ_i(k) in the data) | E = μ, σ = 0.3·μ, CV ≈ 0.3, χ² against `scipy.stats.nbinom(r, p)` | `test_negative_binomial` | ✅ |
| 6 | `nb_params` when c² ≤ 1/μ | `ValueError` (also for a vector with one bad element) | `test_nb_params_rejects_low_mean` | ✅ |
| 7 | Seasonality (4.2)–(4.3) | monthly mean of D/μ_i ≈ s_m; κ = 0 gives a flat path; scaled indices average 1 over months for any κ; non-positive scaled indices rejected (`ValueError` at κ = 6) | `test_seasonality` | ✅ |
| 8 | Calendar | 365 days; month lengths; day 365 is January again | `test_calendar` | ✅ |
| 9 | Regional delivery L_r (4.11) | region 0 ∈ {1; 2} with share 0.5; other regions ≡ 1 | `test_regional_delivery` | ✅ |
| 10 | Reproducibility | the same (seed, rep) gives identical `InputPaths`; another rep differs; shapes, integer dtypes and L_c bounds as specified | `test_reproducibility` | ✅ |
| 11 | Stream independence | changing `p_insp` or `sea_shift` leaves demand, L_r and the production stage unchanged; `sea_shift` shifts the sea stage by exactly that amount | `test_stream_independence` | ✅ |
| 12 | Independence of regions | pairwise demand correlation ≈ 0 (each \|ρ\| < z/√T) | `test_regions_independent` | ✅ |
| 13 | CW initial residual pipeline (not in the original list) | length ⌈max L_c / R_c⌉, values bounded by max L_c − R_c | `test_init_residual` | 🟡 |
| 14 | Common random numbers at the input level (not in the original list) | `InputPaths` do not change when push (k, a, b, g) or pull (f) parameters change; arrays are read-only; `N`, `T`, `n_reviews` consistent with ⌈T / R_c⌉; mismatched shapes rejected (`ValueError`) | `test_crn_shared_across_policies` | ✅ |

Notes:

* **Row 7, annual mean.** The planned wording was "the annual mean does not depend on κ". The
  month-indexed mean is exactly 1 for every κ, but with unequal month lengths the *day-weighted*
  annual mean is 1 + κ·δ with δ ≈ 0.0014 (a short, low February). The test pins this down instead
  of asserting exact independence. The document states exact independence below (4.3); decide
  whether to correct the document or normalise the indices by day weights.
* **Row 13** encodes the provisional assumption about the CW pipeline at t = 0 (open question,
  see README). Revisit when that assumption is settled. The report only says the initial state is
  "conditional" and defers the values to chapter 5.
* **Row 14.** Covers the inputs only; the model-level check (both policies in one replication
  consume identical paths during a run) stays in `test_limits.py` row 4.
* **Factor X4, number of regions N.** Not supported by the inputs yet: `REGIONS` and
  `DemandParams` fix N = 4 and `STREAMS` only has `demand_0..3`. X4 as the mean CW lead time works.
  Needed only if the experiment design picks N for X4.
* **Day indexing.** The report counts days k = 1..T; `InputPaths` is 0-based (d = k − 1), see the
  module docstring of `src/inputs/paths.py`.

## `tests/test_deterministic.py` — hand-computed trajectory (step 2)

Constant demand D = (12, 20, 30, 40), constant delivery times (L_r = 2 to region 0, 1 to the others),
L_c = 5, `OrderMean` policy, T = 20, T_w = 8; the expected day-by-day table is a literal in the test,
worked out by hand and cross-checked with an independent loop that shares no code with the model.
The scenario includes a CW shortage (day 1: proportional allocation 6/10/15/20 of 51 units) and lost
sales in the warm-up.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | `on_hand`, in-transit and IP of the CW and region 0 over 20 days | match the hand table day by day (arrival, demand, order, allocation order of section 3.4) | `test_hand_trajectory` | ✅ |
| 2 | Arrival timing | order placed on day k arrives on day k + L and not earlier; goods arriving on day k are sellable on day k | `test_arrival_timing` | ✅ |
| 3 | Sales and lost sales | min(D, on_hand) sold, the rest lost (region 0: 18 lost in the warm-up); β from (4.32) equals the hand value (1.0 over K, 0 lost) | `test_sales_lost_and_beta` | ✅ |
| 4 | Statistics reset at T_w | |K| = 12 days; Ī = 782, Ī_tr = 607 averaged over days T_w + 1 … T only (the whole-run mean differs); order counts over K | `test_statistics_reset_at_Tw` | ✅ |

## `tests/test_invariants.py` — balance invariants (step 2)

Four scenarios × three replications (`OrderMean`; push and pull are added in step 3): CW shortage
(empty start, orders ×1.4), default start, lost sales (orders ×0.6), no shortage (ample CW stock).
The model checks the invariants every day (`check=True`); the test recomputes them independently.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Regional balance (4.15) on random runs, several seeds | M_0 + X_i(t) = M_t(on_hand) + sales; demand = sales + lost (and demand = Σ of the input path) | `test_balances_on_random_runs` | ✅ (OrderMean only; push/pull in step 3) |
| 2 | Network balance (4.16) | on_hand(CW) + Σ on_hand_i + in-transit + sales = W_0 + Q_CW(t) | `test_balances_on_random_runs` | ✅ (OrderMean only) |
| 3 | Allocation constraints (4.14) in every run | 0 ≤ x_i ≤ q_i and Σ x_i ≤ CW stock, every allocation call recorded and re-checked | `test_balances_on_random_runs`, `test_bad_policy_is_rejected` | ✅ |
| 4 | Integrality and sign | all stocks are `int` and ≥ 0; non-integer / negative orders rejected | `test_balances_on_random_runs`, `test_bad_policy_is_rejected` | ✅ |
| 5 | A scenario with frequent CW shortage and one with none | invariants hold in both; the shortage scenarios have ≥ 1 allocation with Σq > stock, the ample one none | `test_balances_on_random_runs` | ✅ |
| 6 | The checker itself (not in the original list) | tampering with a stock, a lost counter, Q_CW or making a stock negative raises `InvariantError`; over-allocation and negative orders raise | `test_checker_detects_violations`, `test_bad_policy_is_rejected` | ✅ |

Note: initial state (stocks and CW pipeline) is the provisional assumption of `InitialStateParams`;
the hand table depends on it only through the values set explicitly in the test.

## `tests/test_allocation.py` — allocation under CW shortage

| # | Checked | Expected | Status |
|---|---|---|---|
| 1 | Push, proportional rule (4.25) | x_i = ⌊q_i·min(1, stock/Σq)⌋; Σ x ≤ stock; leftover from rounding ≤ N − 1 units | ⬜ |
| 2 | Push, no shortage | x_i = q_i for all regions | ⬜ |
| 3 | Pull, penetration order (4.31) | regions served in descending (B − IP)/B; each filled to its order before the next | ⬜ |
| 4 | Pull, ties and zero stock | deterministic tie-break; x = 0 when the CW is empty | ⬜ |
| 5 | Both rules | satisfy (4.14) on random inputs | ⬜ |

## `tests/test_limits.py` — limiting cases

| # | Checked | Expected | Status |
|---|---|---|---|
| 1 | Very large buffer / safety factor (pull f → ∞, push k → ∞) | β → 1 | ⬜ |
| 2 | Zero buffer / no replenishment after the initial stock | β → 0 once the initial stock is sold | ⬜ |
| 3 | β and Ī are non-decreasing in the control parameter (k or f) on common random numbers | holds (basis for bisection in (4.35)) | ⬜ |
| 4 | Common random numbers | both policies in one replication consume identical demand and delivery paths | ⬜ |

## Suggested additions (not in the original plan; need approval before writing)

| Module | Proposed check |
|---|---|
| `forecast/holt_winters.py` | exact recursion (4.17)–(4.19) on a short hand-worked series; a purely seasonal series is forecast without error; MAD (4.21) update |
| `policies/dbm.py` | zone thresholds (4.29); "too much red" / "too much green" triggers and cool-down (4.30); buffer never below B_min |
| `experiment/calibrate.py` | bisection (4.35) returns θ\* with β(θ\*) ≥ β\* on a stub monotone response |

## Mapping to the report

Chapter 6 reports: the input check table (`check-inputs`, rows 1–12 above), the hand-computed
trajectory (`test_deterministic`), invariant checks over many runs (`test_invariants`), allocation
cases and limit cases. Report-facing tables and figures are generated in Ukrainian; the tests and
this plan stay in English.
