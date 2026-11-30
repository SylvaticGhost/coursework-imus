# Test plan

Verification plan for the simulation model (report chapter 6). Each row is one check: what is
verified, the expected result, the test that implements it and its status. Keep this file in sync
with `tests/`: when a test is added, renamed or its tolerance changes, update the row in the same
change. Formula numbers refer to the planning document (see `README.md`).

Status: ✅ implemented and passing · 🟡 implemented, depends on an assumption not yet in the report · ⬜ planned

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
| 13 | CW initial residual pipeline (not in the original list) | length ⌈max L_c / R_c⌉, values bounded by max L_c − R_c | `test_init_residual` | ✅ |
| 14 | Common random numbers at the input level (not in the original list) | `InputPaths` do not change when push (k, a, b, g) or pull (f) parameters change; arrays are read-only; `N`, `T`, `n_reviews` consistent with ⌈T / R_c⌉; mismatched shapes rejected (`ValueError`) | `test_crn_shared_across_policies` | ✅ |

Notes:

* **Row 7, annual mean.** The month-indexed mean is exactly 1 for every κ, but with unequal month
  lengths the *day-weighted* annual mean is 1 + κ·δ with δ ≈ 0.0014 (a short, low February). The test
  pins this down. Resolved in the report: the text below (4.3) now states the 1 + 0.0014·κ factor
  (≤ 0.3 % for κ ∈ [0; 2]) and that it is neglected; the indices are not renormalised.
* **Row 13** encodes the CW pipeline at t = 0 as fixed in report section 5.6 (batches ordered on days
  −7, −14, …, each arriving ⌈L_c⌉ days after its order, lead times from the `init` stream).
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

Note: the default initial state (stocks and CW pipeline) is that of report section 5.6 (`InitialStateParams`);
the hand table does not depend on it: it sets its own initial values explicitly.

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
| 6 | Start from config | ℓ_0 = 7μ, u_0 = 0, MAD_0 = 0; week → month of its middle day; κ-scaled indices | `test_initial_state_from_config` | ✅ |
| 7 | Invalid input | a, b, g unset or outside (0; 1), bad season, ℓ ≤ 0, y < 0 → `ValueError`; level driven ≤ 0 → `ForecastError` | `test_invalid_input` | ✅ |
| 8 | Input season array is copied, not mutated | unchanged after updates | `test_does_not_mutate_input_season` | ✅ |
| 9 | Tracking the model's own demand (6 years, region 0, a = 0.2, b = 0.05, g = 0.1) | mean error within 4 SE of 0; mean \|e\|/ŷ < 0.15; mean σ_w / sd(e) ∈ (0.7; 1.4) | `test_tracks_simulated_weekly_demand` | ✅ |

Notes: row 6 checks the start rules stated in report section 4.4 (week → month of its middle day, scaled indices, MAD_0 = 0).
Row 9 bounds are loose by design (seed fixed): they catch a broken recursion, not a mistuned a, b, g.
Observed: bias ≈ 0.08 SE, mean |e|/ŷ ≈ 0.10, σ_w / sd(e) ≈ 0.95.

## `tests/test_push.py` — push policy (step 3)

Expected s, S are literals from an independent script (own calendar and D̂(H), no shared code), k = 2,
a = 0.2, b = 0.05, g = 0.1 (not tuned yet). Region 1 = Atlanta (L̄ = 1, σ_L = 0), region 0 = South Florida
(L̄ = 1.5, σ_L = 0.5), CW (L̄ = 110.38, σ_L = 7.31 from (4.10)).

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | s, S at start, MAD_0 = 0 (4.22)–(4.23) | Atlanta (2098; 3934), South Florida (2508; 4356), CW (106817; 112318) | `test_initial_levels` | ✅ |
| 2 | s, S with forecast error (MAD = 100 → σ_w = 125) and with k = 0 | Atlanta (2365; 4201), SF (2626; 4474), CW (106862; 112362); k = 0 gives s = D̂(L̄ + R), S − s = D̂(R) ± 1 | `test_reorder_levels_with_forecast_error` | ✅ |
| 3 | Order quantity (4.24) | IP < s → S − IP; IP = s and IP > s → 0; IP includes goods in transit (4.12)–(4.13) | `test_order_quantity_rule` | ✅ |
| 4 | Weekly update (event 7) | day 0 sets the baseline only; no update on days 1–6; day 7, 14: y = increment of sales; s, S recomputed | `test_weekly_update_timing_and_observation` | ✅ |
| 5 | CW input | the CW observes the sum of the regional q_i placed in the week, not its own orders; the accumulator is reset | `test_cw_forecasts_regional_orders` | ✅ |
| 6 | Parameters, review periods | a, b, g, k = `None` → `ValueError`; R_r = R_c = 7 | `test_parameters_and_review_periods` | ✅ |
| 7 | β grows with k on common random numbers (k = 0; 1; 2; 3, one seed) | non-decreasing and β(3) > β(0) + 0.02 | `test_fill_rate_grows_with_safety_factor` | ✅ |

Notes: rows 1, 4, 5 check the push rules stated in report sections 4.4 and 5.3 (forecast week = the last seven
days including the update day; regional orders q_i as the CW's input; s and S rounded separately; L̄ = E[L_c]
unrounded, the half-day gap to ⌈L_c⌉ absorbed by k).

## `tests/test_dbm.py` — buffer zones and DBM rule (step 3)

`BufferManager` alone, B = 300, B_min = 150, W = 7, θ_R = 0.5, k_G = 2, step 1/3.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Zone edges (4.29), exact | ρ = 1/3 yellow, ρ = 2/3 red, just below green / yellow; stock above B green; B = 301 edges | `test_zone_edges`, `test_zone_edges_exact_for_awkward_buffer` | ✅ |
| 2 | "Too much red" (4.30) | fires on the 4th red day of 7 (3 → nothing), not earlier; the window slides; ⌈4/3·B⌉ for B = 300, 301, 302, 5, 1000 | `test_too_much_red_needs_four_red_days_of_seven`, `test_red_window_slides`, `test_increase_rounds_up` | ✅ |
| 3 | "Too much green" | fires after exactly 2W consecutive green days; a yellow day resets the streak; ⌊2/3·B⌋ and B_min floor | `test_too_much_green_after_exactly_two_windows`, `test_non_green_day_resets_the_green_streak`, `test_decrease_rounds_down_and_respects_B_min` | ✅ |
| 4 | Cool-down | after a change counters are cleared and B is frozen for W days; the counters keep counting meanwhile (section 4.5) | `test_cooldown_blocks_changes_for_W_days_and_resets_counters`, `test_cooldown_applies_after_decrease_too` | ✅ |
| 4a | Buffer in hand (CW variant of (4.29), section 4.5) | B = 300, allowance 150: edges at stock 100 (yellow) and 50 (red); allowance 0 = plain rule; allowance ≥ B → `ValueError`; stock 60 for 2W days ratchets the whole-buffer rule but not the in-hand rule | `test_zone_against_the_buffer_in_hand`, `test_allowance_stops_the_red_ratchet` | ✅ |
| 5 | Windows and invalid input | W_i = 7, W_CW = 118; B_0 < B_min, B_min < 1, W = 0, f < 1, bad zone edges → `ValueError` | `test_regional_and_cw_windows_from_config`, `test_invalid_arguments` | ✅ |

## `tests/test_pull.py` — pull policy (step 3)

Expected d_max, B_0, B_min are literals from an independent script (own calendar, exact decimals), f = 1.2.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Initial buffers (2.3), (4.26)–(4.27) | Atlanta d_max 378.46, (B_0; B_min) = (909; 757); South Florida (T_rep 2.5) 381.0, (1143; 953); CW 987.756, (139128; 115940); W from config | `test_initial_buffers` | ✅ |
| 2 | d_max window | flat demand; whole days plus a fractional last day; wrap over the year end; window longer than a year | `test_d_max_window`, `test_buffer_sizes_round_up` | ✅ |
| 3 | Order quantity (4.28) | max(0, B − IP); IP includes goods in transit; never negative | `test_order_quantity_rule` | ✅ |
| 4 | Parameters, review periods | f = `None` → `ValueError`; regions every day, CW every R_c = 7 | `test_parameters_and_review_periods` | ✅ |
| 5 | T_DBM every day, also for the CW | red every day: the buffer changes on day 4 (region, θ_R·W = 3.5) and on day 59 (CW, W = 118) | `test_dbm_runs_every_day_on_every_node` | ✅ |
| 6 | Full run with check | no `InvariantError`; B ≥ B_min; consecutive changes of one buffer > W days apart; B_CW never exceeds B_0 (no ratchet) | `test_buffers_on_a_full_run` | ✅ |
| 7 | CW pipeline allowance A_CW(k) (section 4.5) | flat μ = 900, L̄ = 110 → 99 000 every day; step μ (1000 on days 0–99, else 500), L̄ = 10: day 0 → 5 500, day 9 → 10 000, day 100 → 9 500; from config: mean = mean μ · L̄ (±1), below B_min,CW; only the CW gets it | `test_cw_allowance_by_hand`, `test_cw_allowance_from_config_and_only_for_the_cw` | ✅ |

Notes: rows 1–2 check the d_max window and rounding stated in report section 4.5 after (4.27).
**CW zone** (resolved 30.11, README, Pull rules): zones of the CW use the buffer in hand B_CW − A_CW(k); the
ratchet to ≈ 275 000 is gone (row 6). β ≈ 0.99 already at f = 1, so the calibration (4.35) for pull still ends at
`LOWER_BOUND`; no test asserts β monotone in f for pull (`test_limits` row 3).

## `tests/test_allocation.py` — allocation under CW shortage

Push and the temporary order-mean policy share `proportional_floor` and are both tested in rows 1–2.

| # | Checked | Expected | Status |
|---|---|---|---|
| 1 | Push, proportional rule (4.25) | x_i = ⌊q_i·min(1, stock/Σq)⌋ exactly (Fractions); Σ x ≤ stock; leftover from rounding ≤ N − 1 units; hand cases (12, 20, 30, 40 of 51 → 6, 10, 15, 20) | ✅ `test_proportional_rule_on_shortage` |
| 2 | Push, no shortage | x_i = q_i for all regions (also stock = Σq); empty CW ships nothing | ✅ `test_no_shortage_fills_every_order` |
| 3 | Pull, penetration order (4.31) | regions served in descending (B − IP)/B (Tampa, Atlanta, S. Florida, Orlando in the hand case); each filled to its order before the next; no shortage → x = q; a subset of regions | ✅ `test_pull_serves_regions_in_descending_penetration` |
| 4 | Pull, ties and zero stock | ties go to the lower region index; x = 0 when the CW is empty | ✅ `test_pull_ties_and_empty_cw` |
| 5 | All rules | satisfy (4.14) on random inputs (integer, 0 ≤ x ≤ q, Σx ≤ stock; pull ships the whole stock on shortage) | ✅ `test_allocation_satisfies_the_cw_constraint` |

## `tests/test_limits.py` — limit cases (chapter 6)

Full horizon, 2–3 replications from the verification streams (`VerifyParams.rep_offset = 3000`), push k = 0,
pull f = 1 unless stated. The report table 6.5 (`verify`) runs the same cases with n₀ = 10 replications.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Very large safety factor / buffer (push k = 6; pull f = 4 with DBM switched off) | β > 0.999 | `test_large_safety_stock_or_buffer_gives_full_service` | ✅ |
| 2 | No replenishment (order-mean with scale 0) | β = 0 over K (the initial stock is sold before T_w), lost = demand, Ī_tr = 0 | `test_no_replenishment_gives_zero_service` | ✅ |
| 3 | β and Ī increase with k on common random numbers (push, k = −1.5, −0.5, 0.5, 1.5) | strictly increasing means | `test_push_criteria_grow_with_k_on_common_random_numbers` | ✅ |
| 4 | Common random numbers at the model level | push and pull of one replication read identical demand, L_c, L_r, initial pipeline; equal demand totals | `test_both_policies_consume_the_same_inputs` | ✅ |
| 5 | Little's law (6.1) | Ī_tr within 2 % of λ·E[⌈L_c⌉] + Σ λ_i·E[L_r,i] (λ_i = sales per day over K) | `test_littles_law_for_the_in_transit_stock` | ✅ |
| 6 | DBM verification switch (`PullParams.dbm_enabled = False`) | every buffer stays at B_0 for the whole run | `test_dbm_switch_freezes_the_buffers` | ✅ |

Notes: pull is **not** monotone in f (figure 6.2): DBM moves every buffer towards B_min whatever B_0 is, so f only
shapes the transient (at f = 4 the CW buffer first grows to 618 344, then shrinks six times to B_min by day ≈ 1283).
Hence no monotonicity test for pull, and the limit "large f → β → 1" is checked with DBM switched off.

## `tests/test_verify.py` — report tables of chapter 6

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Tables 6.2 (trajectory, criteria) and 6.3 (rules) from `src/experiment/cases.py` | every row "так" (expected = obtained) | `test_hand_tables_match` | ✅ |
| 2 | Mutations (phantom unit, hidden demand, hidden CW order, over-allocation on day 101) | each caught by the run-time checker on that day | `test_every_mutation_is_caught_on_its_day` | ✅ |
| 3 | Table 6.4 counts | runs × T daily checks, > 0 allocation checks, 0 violations; cached runs not counted twice | `test_invariant_table_counts_every_check` | ✅ |

## `tests/test_calibrate.py` — calibration (4.35) (step 4)

Bisection on stub responses with known roots, then on the model with T = 730, T_w = 100, β\* = 0.99 so the
push root is interior (tuned a, b, g from the defaults). tol = 1e-3.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Bisection, β = 1 − e^(−θ), β\* = 0.95 | θ\* ∈ [ln 20; ln 20 + tol]; β(θ\*) ≥ β\*, β(θ\* − tol) < β\*; 2 + ⌈log₂(range/tol)⌉ evaluations | `test_bisection_finds_the_root_of_a_monotone_response` | ✅ |
| 2 | Boundaries | β(lo) ≥ β\* → `LOWER_BOUND`, θ = lo, one evaluation; β(hi) < β\* → `CalibrationError`; bad bracket / tol → `ValueError` | `test_target_met_at_lower_end_and_unreachable_target` | ✅ |
| 3 | Step and noisy response | θ\* in the first feasible tol-interval; result feasible when β is non-monotone below the root | `test_step_response_lands_in_the_first_feasible_interval` | ✅ |
| 4 | Push on the model | status `ROOT`, β(θ\*) ≥ β\* and β(θ\* − tol) < β\* recomputed; β, Ī are means of the per-replication `Result`s; repeat call identical; n_rep from the config | `test_push_root_on_the_model`, `test_default_replications_from_config` | ✅ |
| 5 | Pull boundary | target below β(f = 1) → `LOWER_BOUND`, f = 1 | `test_pull_boundary_is_reported` | ✅ |
| 6 | CRN | the same `paths` for all θ and both policies are not modified; equal to a fresh `build_paths` | `test_common_random_numbers_across_theta_and_policies` | ✅ |
| 7 | Validation | unknown policy, lo ≥ hi, n_rep < 1, empty paths, a = `None` → `ValueError`; bad `CalibrationParams` | `test_validation` | ✅ |
| 8 | Push at the default β\* = 0.95 | status `ROOT` with k\* in (−1.5; 0): the target needs a negative safety factor (tuned a, b, g; T = 1095, 3 replications); β(k\*) ≥ β\*, one tol below < β\* | `test_push_reaches_the_target_at_a_negative_safety_factor` | ✅ |
| 9 | Saved calibrations | JSON round trip (push root and pull boundary); `apply_calibrations` sets only k / f; a file with the wrong parameter name → `ValueError` | `test_saved_calibration_round_trip_and_apply` | ✅ |

Note: pull ends at the boundary f = 1 with the default β\* (README, Pull rules); no test depends on it
except row 5, which builds its own target.

## `tests/test_tune.py` — Holt–Winters constants (step 4)

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Weekly series | shape (n_rep·N, 312); week w = days 7w+1 … 7w+7 of the pilot streams (rep_offset 1000 …), μ_i attached; differs from the experiment replication | `test_weekly_series_alignment_and_pilot_streams` | ✅ |
| 2 | Criterion by hand | one week, ŷ = 7·300·0.88 = 1848, y = 2000 / 1700 → MSE = (152² + 148²)/2; a series equal to the initial forecast has MSE 0 | `test_mean_squared_error_by_hand` | ✅ |
| 3 | g is not identifiable in one year | MSE over 52 weeks is identical for g = 0.01, 0.2, 0.9; over the whole horizon it is not | `test_error_is_flat_in_g_within_the_first_year` | ✅ |
| 4 | Optimiser | within bounds, MSE equals the criterion at the result, no worse than five reference points ((0.2, 0.05, 0.1), …, both corners), deterministic | `test_tuning_is_no_worse_than_reference_points` | ✅ |
| 5 | Stored defaults | `PushParams` a = b = 0.001, g = 0.048 equal the tuning result (a, b on the lower bound) | `test_defaults_are_the_tuning_result` | ✅ |
| 6 | Validation | bad `TuneParams` → `ValueError` | `test_parameter_validation` | ✅ |

Notes: the tuning window (pilot replications, whole horizon) deviates from the report's "transition year";
see README, Holt–Winters tuning.

## `tests/test_recorder.py` — daily trace (step 4)

T = 730, T_w = 100, push k = 0, pull f = 1.2, replication 0 (1 for row 3).

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Opt-in | `Result` with and without a recorder is identical (both policies) | `test_recorder_does_not_change_the_run` | ✅ |
| 2 | Agreement with the criteria | mean of the network on-hand over d ≥ T_w = Ī (4.33), of in-transit = Ī_tr (4.34), Σ lost, Σ sales / demand = β (4.32), CW orders | `test_series_agree_with_the_criteria` | ✅ |
| 3 | Demand split | daily sales + lost = input demand for every region and day; day-0 sales = min(D, I₀,i); stocks ≥ 0 | `test_daily_sales_and_losses_split_the_input_demand` | ✅ |
| 4 | Pull snapshot | day-0 buffers B_CW = 139 128, B_region0 = 1143 (f = 1.2), B ≥ B_min, zone codes ∈ {0, 1, 2}, no NaN; push traces nothing extra | `test_pull_snapshot_traces_the_buffers` | ✅ |
| 5 | CSV | `daily_state` round trip: T rows, columns equal the arrays | `test_csv_round_trip` | ✅ |

## `tests/test_replications.py` — replications and intervals (step 4)

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Interval by hand | values 1 … 4: mean 2.5, sd √(5/3), half-width t₀.₉₇₅,₃·sd/2; n = 1 gives NaN; empty input → `ValueError` | `test_summary_by_hand` | ✅ |
| 2 | Workers | `workers = 2` gives results identical to `workers = 1` (both policies) | `test_parallel_run_equals_serial_run` | ✅ |
| 3 | Streams and CRN | replication numbers select the streams (`rep_offset`); both policies see the same demand on the same replication | `test_replication_numbers_select_the_streams`, `test_policies_see_the_same_demand_on_the_same_replication` | ✅ |
| 4 | `Sample.summary` | field name or function of a `Result` | `test_sample_summary_uses_result_fields_and_functions` | ✅ |
| 5 | Daily series | shape (n, T), equals the recorder series, workers do not matter | `test_daily_series_shape_and_workers` | ✅ |
| 6 | Validation | n < 1, offset < 0, workers < 1, unknown policy, θ not set → `ValueError` | `test_validation` | ✅ |

## `tests/test_welch.py` — warm-up length (step 4)

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | Moving average | y = 1 … 7: h = 1 → 1 … 6, h = 2 → 1 … 5 (shrinking window at the start); length n − h; bad h → `ValueError` | `test_moving_average_by_hand` | ✅ |
| 2 | Settling day | 100 + 200·e^(−i/30), tol 5 % → day 111, level 100; flat series → day 0; linear trend → `NOT_SETTLED` | `test_settling_day_on_synthetic_series` | ✅ |
| 3 | Suggestion | longest settling day rounded up to whole weeks (15 → 21); `None` if one policy did not settle | `test_recommended_warmup_rounds_up_to_weeks` | ✅ |
| 4 | On the model | shapes (T, T − h), θ = k_mid / f_mid, status consistent with `settle_day`, workers do not change the numbers | `test_welch_on_the_model` | ✅ |
| 5 | Own streams | other `rep_offset` gives another series | `test_welch_uses_its_own_pilot_streams` | ✅ |
| 6 | Validation | bad `WelchParams` → `ValueError` | `test_parameter_validation` | ✅ |

## `tests/test_cli.py` — commands and figures (step 4)

One chain (`tune-hw`, `welch`, `calibrate --policy push`, `run --f 1.2 --trace`) on T = 730, T_w = 100, 2 replications.

| # | Checked | Expected | Test | Status |
|---|---|---|---|---|
| 1 | `tune-hw` | `tune_hw.json` with a, b, g in (0, 1) | `test_tune_hw_writes_the_constants` | ✅ |
| 2 | `welch` | `welch.csv` (T rows, smoothed column ends in NaN), `welch.json`, configured T_w unchanged, exit code 1 iff no suggestion | `test_welch_files` | ✅ |
| 3 | `calibrate` and `run` | calibration files; Ukrainian headers in the report tables; `run` takes θ from `calibration.json` for push and from `--f` for pull | `test_calibrate_files_and_run_uses_the_saved_theta` | ✅ |
| 4 | Intervals in the summary | β mean in (0.5; 1], half-width ≥ 0, n = 2, per-region rows | `test_run_reports_confidence_intervals` | ✅ |
| 5 | Trace and figures | `daily_state_*.csv`, `make_figures` writes `welch.png`, `calibration_push.png`, `run_trajectories.png`, `dbm_buffers.png` | `test_trace_files_and_figures` | ✅ |
| 6 | Errors | missing θ → exit code 2 with a hint, no output file; T_w ≥ T → `ValueError`; unknown policy rejected | `test_run_without_a_parameter_fails_clearly`, `test_invalid_horizon_is_rejected` | ✅ |
| 7 | Plot functions | the four figure functions write non-empty PNGs from synthetic data | `test_figures_from_synthetic_data` | ✅ |

Notes: figure content (labels, colours) is not asserted, only that the files are produced; check them by eye.
With zones by on-hand stock pull needs ≈ 390 days to settle (the CW buffer ratchet, README); see `outputs/welch.json`.

## Suggested additions (not in the original plan; need approval before writing)

| Module | Proposed check |
|---|---|
| `policies/dbm.py` | done: see `tests/test_dbm.py` above |
| `experiment/calibrate.py` | done: see `tests/test_calibrate.py` above |
| `stats/recorder.py`, `experiment/replications.py`, `experiment/welch.py`, `cli.py`, `plots.py` | done: see the step 4 sections above |

## Mapping to the report

Chapter 6 tables are produced by `python -m src verify` (needs `outputs/calibration.json`) into
`outputs/verify_*.csv` with Ukrainian headers, plus `figures/fig6_2_monotonicity.png`:
6.1 input check (`check-inputs`), 6.2 hand trajectory and criteria (`cases.DET_*`), 6.3 control rules
(`cases`), 6.4 invariant checks of every verification run and mutations, 6.5 limit cases, Little's law (6.1),
monotonicity (figure 6.2), number of replications (6.2), confidence intervals (6.3). The hand values live in
`src/experiment/cases.py` and are shared with `test_deterministic` and `test_verify`. Tests and this plan stay
in English.
