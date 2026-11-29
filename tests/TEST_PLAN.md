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

Four scenarios × three replications × three policies (`OrderMean`, push, pull):
CW shortage (empty start, orders ×1.4), default start, lost sales (orders ×0.6), no shortage (ample CW
stock). Push uses a = 0.2, b = 0.05, g = 0.1 and k = 1.0 / 1.65 / 0 / 1.65 for the four scenarios; the
shortage expectation for push is "≥ 1 shortage allocation" in the first three and unchecked in the
last (push orders by its own s, S, so a CW shortage is possible even with an ample start). Pull uses
f = 1.0 / 1.2 / 1.0 / 1.2; the shortage expectation is checked only in the empty-start scenario (day 0
orders meet an empty CW), unchecked in the others.
The model checks the invariants every day (`check=True`); the test recomputes them independently.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Regional balance (4.15) on random runs, several seeds | M_0 + X_i(t) = M_t(on_hand) + sales; demand = sales + lost (and demand = Σ of the input path) | `test_balances_on_random_runs` | ✅ (OrderMean, push, pull) |
| 2 | Network balance (4.16) | on_hand(CW) + Σ on_hand_i + in-transit + sales = W_0 + Q_CW(t) | `test_balances_on_random_runs` | ✅ (OrderMean, push, pull) |
| 3 | Allocation constraints (4.14) in every run | 0 ≤ x_i ≤ q_i and Σ x_i ≤ CW stock, every allocation call recorded and re-checked | `test_balances_on_random_runs`, `test_bad_policy_is_rejected` | ✅ |
| 4 | Integrality and sign | all stocks are `int` and ≥ 0; non-integer / negative orders rejected | `test_balances_on_random_runs`, `test_bad_policy_is_rejected` | ✅ |
| 5 | A scenario with frequent CW shortage and one with none | invariants hold in both; the shortage scenarios have ≥ 1 allocation with Σq > stock, the ample one none | `test_balances_on_random_runs` | ✅ |
| 6 | The checker itself (not in the original list) | tampering with a stock, a lost counter, Q_CW or making a stock negative raises `InvariantError`; over-allocation and negative orders raise | `test_checker_detects_violations`, `test_bad_policy_is_rejected` | ✅ |

Note: initial state (stocks and CW pipeline) is the provisional assumption of `InitialStateParams`;
the hand table depends on it only through the values set explicitly in the test.

## `tests/test_forecast.py` — Holt–Winters and MAD (step 3)

Hand table: season m = 2, a = b = g = ω = 1/2, ℓ_0 = 100, c = (1.2; 0.8), y = (132; 72; 126); expected
values worked out by hand and cross-checked with an exact-fraction loop (no shared code). a, b, g are not
tuned yet, so tests set them explicitly (`tune-hw` is step 4).

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Recursion (4.17)–(4.19), MAD (4.21) | ŷ_t, ℓ, u, c, MAD after each of 3 weeks match the hand table to 1e-12 | `test_recursion_hand_table` | ✅ |
| 2 | Purely seasonal series | forecast error 0, ℓ constant, u = 0, c unchanged, MAD = 0 | `test_pure_seasonal_series_has_no_error` | ✅ |
| 3 | h-step forecast (4.20) | (ℓ + h·u)·c_(t+h−m), h = m uses the freshly updated c_t; h ∉ [1; m] rejected | `test_multi_step_forecast` | ✅ |
| 4 | MAD / σ_w (4.21) | σ_w = 1.25·MAD; MAD_0 is smoothed, not replaced | `test_mad_and_sigma` | ✅ |
| 5 | D̂(H) of (4.22) | whole weeks summed, last week proportional; H outside [0; 7m] rejected | `test_cumulative_demand` | ✅ |
| 6 | Start from config | ℓ_0 = 7μ, u_0 = 0, MAD_0 = 0; week → month of its middle day; κ-scaled indices | `test_initial_state_from_config` | 🟡 |
| 7 | Invalid input | a, b, g unset or outside (0; 1), bad season, ℓ ≤ 0, y < 0 → `ValueError`; level driven ≤ 0 → `ForecastError` | `test_invalid_input` | ✅ |
| 8 | Input season array is copied, not mutated | unchanged after updates | `test_does_not_mutate_input_season` | ✅ |
| 9 | Tracking the model's own demand (6 years, region 0, a = 0.2, b = 0.05, g = 0.1) | mean error within 4 SE of 0; mean \|e\|/ŷ < 0.15; mean σ_w / sd(e) ∈ (0.7; 1.4) | `test_tracks_simulated_weekly_demand` | ✅ |

Notes: row 6 depends on the assumptions listed in the README (week→month rule, scaled indices, MAD_0 = 0).
Row 9 bounds are loose by design (seed fixed): they catch a broken recursion, not a mistuned a, b, g.
Observed: bias ≈ 0.08 SE, mean |e|/ŷ ≈ 0.10, σ_w / sd(e) ≈ 0.95.

## `tests/test_push.py` — push policy (step 3)

Expected s, S are literals from an independent script (own calendar and D̂(H), no shared code), k = 2,
a = 0.2, b = 0.05, g = 0.1 (not tuned yet). Region 1 = Atlanta (L̄ = 1, σ_L = 0), region 0 = South Florida
(L̄ = 1.5, σ_L = 0.5), CW (L̄ = 110.38, σ_L = 7.31 from (4.10)).

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | s, S at start, MAD_0 = 0 (4.22)–(4.23) | Atlanta (2098; 3934), South Florida (2508; 4356), CW (106817; 112318) | `test_initial_levels` | 🟡 |
| 2 | s, S with forecast error (MAD = 100 → σ_w = 125) and with k = 0 | Atlanta (2365; 4201), SF (2626; 4474), CW (106862; 112362); k = 0 gives s = D̂(L̄ + R), S − s = D̂(R) ± 1 | `test_reorder_levels_with_forecast_error` | ✅ |
| 3 | Order quantity (4.24) | IP < s → S − IP; IP = s and IP > s → 0; IP includes goods in transit (4.12)–(4.13) | `test_order_quantity_rule` | ✅ |
| 4 | Weekly update (event 7) | day 0 sets the baseline only; no update on days 1–6; day 7, 14: y = increment of sales; s, S recomputed | `test_weekly_update_timing_and_observation` | 🟡 |
| 5 | CW input | the CW observes the sum of the regional q_i placed in the week, not its own orders; the accumulator is reset | `test_cw_forecasts_regional_orders` | 🟡 |
| 6 | Parameters, review periods | a, b, g, k = `None` → `ValueError`; R_r = R_c = 7 | `test_parameters_and_review_periods` | ✅ |
| 7 | β grows with k on common random numbers (k = 0; 1; 2; 3, one seed) | non-decreasing and β(3) > β(0) + 0.02 | `test_fill_rate_grows_with_safety_factor` | ✅ |

Notes: 🟡 rows depend on the push assumptions in the README (forecast week = days d−6 … d; regional
orders q_i as the CW's input; s and S rounded separately; L̄ = E[L_c] unrounded).

## `tests/test_dbm.py` — buffer zones and DBM rule (step 3)

`BufferManager` alone, B = 300, B_min = 150, W = 7, θ_R = 0.5, k_G = 2, step 1/3.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Zone edges (4.29), exact | ρ = 1/3 yellow, ρ = 2/3 red, just below green / yellow; stock above B green; B = 301 edges | `test_zone_edges`, `test_zone_edges_exact_for_awkward_buffer` | ✅ |
| 2 | "Too much red" (4.30) | fires on the 4th red day of 7 (3 → nothing), not earlier; the window slides; ⌈4/3·B⌉ for B = 300, 301, 302, 5, 1000 | `test_too_much_red_needs_four_red_days_of_seven`, `test_red_window_slides`, `test_increase_rounds_up` | ✅ |
| 3 | "Too much green" | fires after exactly 2W consecutive green days; a yellow day resets the streak; ⌊2/3·B⌋ and B_min floor | `test_too_much_green_after_exactly_two_windows`, `test_non_green_day_resets_the_green_streak`, `test_decrease_rounds_down_and_respects_B_min` | ✅ |
| 4 | Cool-down | after a change counters are cleared and B is frozen for W days; the counters keep counting meanwhile (🟡 assumption) | `test_cooldown_blocks_changes_for_W_days_and_resets_counters`, `test_cooldown_applies_after_decrease_too` | 🟡 |
| 5 | Windows and invalid input | W_i = 7, W_CW = 118; B_0 < B_min, B_min < 1, W = 0, f < 1, bad zone edges → `ValueError` | `test_regional_and_cw_windows_from_config`, `test_invalid_arguments` | ✅ |

## `tests/test_pull.py` — pull policy (step 3)

Expected d_max, B_0, B_min are literals from an independent script (own calendar, exact decimals), f = 1.2.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Initial buffers (2.3), (4.26)–(4.27) | Atlanta d_max 378.46, (B_0; B_min) = (909; 757); South Florida (T_rep 2.5) 381.0, (1143; 953); CW 987.756, (139128; 115940); W from config | `test_initial_buffers` | 🟡 |
| 2 | d_max window | flat demand; whole days plus a fractional last day; wrap over the year end; window longer than a year | `test_d_max_window`, `test_buffer_sizes_round_up` | 🟡 |
| 3 | Order quantity (4.28) | max(0, B − IP); IP includes goods in transit; never negative | `test_order_quantity_rule` | ✅ |
| 4 | Parameters, review periods | f = `None` → `ValueError`; regions every day, CW every R_c = 7 | `test_parameters_and_review_periods` | ✅ |
| 5 | T_DBM every day, also for the CW | red every day: the buffer changes on day 4 (region, θ_R·W = 3.5) and on day 59 (CW, W = 118) | `test_dbm_runs_every_day_on_every_node` | ✅ |
| 6 | Full run with check | no `InvariantError`; B ≥ B_min; consecutive changes of one buffer > W days apart | `test_buffers_on_a_full_run` | ✅ |

Notes: 🟡 rows depend on the pull assumptions in the README (d_max window and rounding, cool-down).
**Open issue** (README, Pull assumptions): with zones by stock on hand the CW buffer ratchets to ≈ 275 000
within a year and β ≈ 0.9998 for every f ≥ 1; the calibration (4.35) has no root. No test asserts β
monotone in f for pull until this is settled with the report author (`test_limits` row 3).

## `tests/test_allocation.py` — allocation under CW shortage

Push and the temporary order-mean policy share `proportional_floor` and are both tested in rows 1–2.

| # | Checked | Expected | Status |
|---|---|---|---|
| 1 | Push, proportional rule (4.25) | x_i = ⌊q_i·min(1, stock/Σq)⌋ exactly (Fractions); Σ x ≤ stock; leftover from rounding ≤ N − 1 units; hand cases (12, 20, 30, 40 of 51 → 6, 10, 15, 20) | ✅ `test_proportional_rule_on_shortage` |
| 2 | Push, no shortage | x_i = q_i for all regions (also stock = Σq); empty CW ships nothing | ✅ `test_no_shortage_fills_every_order` |
| 3 | Pull, penetration order (4.31) | regions served in descending (B − IP)/B (Tampa, Atlanta, S. Florida, Orlando in the hand case); each filled to its order before the next; no shortage → x = q; a subset of regions | ✅ `test_pull_serves_regions_in_descending_penetration` |
| 4 | Pull, ties and zero stock | ties go to the lower region index; x = 0 when the CW is empty | ✅ `test_pull_ties_and_empty_cw` |
| 5 | All rules | satisfy (4.14) on random inputs (integer, 0 ≤ x ≤ q, Σx ≤ stock; pull ships the whole stock on shortage) | ✅ `test_allocation_satisfies_the_cw_constraint` |

## `tests/test_limits.py` — limiting cases

| # | Checked | Expected | Status |
|---|---|---|---|
| 1 | Very large buffer / safety factor (pull f → ∞, push k → ∞) | β → 1 | ⬜ |
| 2 | Zero buffer / no replenishment after the initial stock | β → 0 once the initial stock is sold | ⬜ |
| 3 | β and Ī are non-decreasing in the control parameter (k or f) on common random numbers | holds (basis for bisection in (4.35)); push β only is covered by a first sanity check in `test_push.py` row 7 | ⬜ |
| 4 | Common random numbers | both policies in one replication consume identical demand and delivery paths | ⬜ |

## Suggested additions (not in the original plan; need approval before writing)

| Module | Proposed check |
|---|---|
| `policies/dbm.py` | done: see `tests/test_dbm.py` above |
| `experiment/calibrate.py` | bisection (4.35) returns θ\* with β(θ\*) ≥ β\* on a stub monotone response |

## Mapping to the report

Chapter 6 reports: the input check table (`check-inputs`, rows 1–12 above), the hand-computed
trajectory (`test_deterministic`), invariant checks over many runs (`test_invariants`), allocation
cases and limit cases. Report-facing tables and figures are generated in Ukrainian; the tests and
this plan stay in English.
