"""Verification of the model (report chapter 6), command `python -m src verify`.

Each function returns one report table as (header, rows); headers and labels are Ukrainian because
the tables go into the report. Every table states the values of the variables used and compares the
expected with the obtained result, as the course guidelines require for this chapter.

  deterministic_table     hand-computed trajectory of the model core (table 6.2)
  criteria_table          criteria of the same scenario over K (part of table 6.2)
  rules_table             control rules on hand-made inputs (table 6.3)
  mutation_table          the run-time checker catches deliberate bookkeeping errors (table 6.4)
  invariants_table        all balance checks performed by the verification runs (table 6.5)
  limits_table            limit cases, one input or parameter changed at a time (table 6.6)
  little_table            Little's law for the in-transit stock (6.1), table 6.7
  monotonicity            β(θ), Ī(θ) on a grid, common random numbers (figure 6.2)
  replications_table      number of replications (6.2) and the effect of common random numbers (table 6.8)
  intervals_table         criteria with confidence intervals (6.3) at the chosen n (table 6.9)

All runs use the stream numbers `VerifyParams.rep_offset …` (disjoint from calibration, tuning, Welch)
and the same replication numbers for both policies (common random numbers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np
import simpy
from scipy import stats

from ..config import Config
from ..forecast.holt_winters import HoltWinters
from ..inputs.leadtime import sample_Lc
from ..model.invariants import InvariantError
from ..model.network import build_network
from ..model.nodes import CentralWarehouse, Warehouse
from ..policies.dbm import BufferManager
from ..policies.order_mean import OrderMean
from ..policies.pull import Pull
from ..policies.push import Push
from ..rng import Streams
from ..inputs.paths import build_inputs
from ..stats.metrics import Result, compute
from . import cases
from .policies import make_policy, with_theta
from .replications import CONFIDENCE, _map, summarize

POLICIES = ("push", "pull")
NAME_UA = {"push": "push", "pull": "pull", "zero": "без поповнення"}
MATCH, MISMATCH = "так", "НІ"
MUTATION_PHASE = 0.5            # between the CW allocation (0.4) and the end-of-day record (0.9)


# -- one replication with the counters the tables need ------------------------------------------
@dataclass(frozen=True)
class Run:
    kind: str
    rep: int
    result: Result
    sales_region: tuple[float, ...]   # units sold per day over K, by region
    n_daily_checks: int
    n_allocation_checks: int
    n_shortage_days: int


def _policy(cfg: Config, kind: str):
    if kind == "zero":
        return OrderMean(cfg, 0.0)
    return make_policy(cfg, kind)


def _run_job(args) -> Run:
    cfg, kind, rep = args
    paths = build_inputs(cfg, Streams(cfg.random.base_seed, rep))
    env = simpy.Environment()
    net = build_network(env, cfg, _policy(cfg, kind), paths, check=True)
    env.run(until=cfg.horizon.T)
    res = compute(net.collector)
    T_w = cfg.horizon.T_w
    sales = tuple(float(res.beta_region[i] * paths.demand[i, T_w:].sum() / res.days)
                  for i in range(cfg.N))
    return Run(kind, rep, res, sales, net.n_daily_checks, net.n_allocation_checks, net.n_shortage_days)


@dataclass
class Verifier:
    """Runs the verification tables; keeps every run so the invariant table can count all checks."""

    cfg: Config                                  # θ (k, f) must be set for push and pull
    workers: int = 1
    runs: list[tuple[str, Run]] = field(default_factory=list)
    _cache: dict = field(default_factory=dict, repr=False)

    def replicate(self, cfg: Config, kind: str, n: int, label: str) -> list[Run]:
        """Replications rep_offset … rep_offset + n − 1; a repeated request reuses the runs."""
        key = (cfg, kind, n)
        if key not in self._cache:
            v = self.cfg.verify
            out = _map(_run_job, [(cfg, kind, v.rep_offset + r) for r in range(n)], self.workers)
            self.runs += [(label, r) for r in out]
            self._cache[key] = out
        return self._cache[key]

    # -- table 6.2 -------------------------------------------------------------------------------
    @staticmethod
    def deterministic_table():
        _, got = cases.det_trace()
        header = ("Доба", "Запас ЦС", "ЦС у дорозі", "Запас рег. 1", "У дорозі до рег. 1",
                  "Продано рег. 1 наростом", "Втрачено рег. 1 наростом", "Збіг")
        rows = []
        for d, (exp, obt) in enumerate(zip(cases.DET_EXPECTED, got)):
            cells = [str(o) if e == o else f"{e} / {o}" for e, o in zip(exp, obt)]
            rows.append((d + 1, *cells, MATCH if tuple(exp) == tuple(obt) else MISMATCH))
        return header, rows

    @staticmethod
    def criteria_table():
        net, _ = cases.det_trace()
        res = compute(net.collector)
        exp = cases.DET_CRITERIA
        got = {"days": res.days, "I_mean": res.I_mean, "I_tr": res.I_tr, "beta": res.beta,
               "lost": res.lost, "n_orders_cw": res.n_orders_cw}
        labels = {"days": "|K|, діб", "I_mean": "Ī (4.33), од.", "I_tr": "Ī_tr (4.34), од.",
                  "beta": "β (4.32)", "lost": "втрачений попит за K, од.", "n_orders_cw": "замовлень ЦС за K"}
        header = ("Показник", "Очікуване", "Отримане", "Збіг")
        return header, [(labels[k], _fmt(exp[k]), _fmt(got[k]), MATCH if exp[k] == got[k] else MISMATCH)
                        for k in exp]

    # -- table 6.3 -------------------------------------------------------------------------------
    def rules_table(self):
        rows = []

        def add(rule, formula, inputs, expected, obtained, ok=None):
            ok = (expected == obtained) if ok is None else ok
            rows.append((rule, formula, inputs, _fmt(expected), _fmt(obtained), MATCH if ok else MISMATCH))

        hw = HoltWinters(**cases.HW_TOY)
        for t, (y, hand) in enumerate(zip(cases.HW_Y, cases.HW_HAND), start=1):
            y_hat = hw.update(y)
            got = (y_hat, hw.level, hw.trend, *hw._season, hw.mad)
            ok = all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(hand, got))
            add("Холт–Вінтерс, тиждень " + str(t), "(4.17)–(4.21)",
                f"m = 2, a = b = g = ω = 0,5, ℓ₀ = 100, c = (1,2; 0,8), y = {y}",
                _round(hand[:3] + hand[5:]), _round(got[:3] + got[5:]), ok)

        push_cfg = replace(self.cfg, push=replace(self.cfg.push, k=cases.PUSH_HAND_K, **cases.PUSH_HAND_ABG))
        push = Push(push_cfg)
        for idx, exp in cases.PUSH_HAND_LEVELS.items():
            node = CentralWarehouse(0) if idx is None else Warehouse(idx, 0)
            push.init_node(node, push_cfg)
            add("push: s, S на старті", "(4.22)–(4.23)", f"{_node_ua(idx)}, k = 2, MAD₀ = 0",
                exp, (node.state["s"], node.state["S"]))
        node = Warehouse(1, 0)
        push.init_node(node, push_cfg)
        s, S = node.state["s"], node.state["S"]
        for ip, exp in ((s - 1, S - (s - 1)), (s, 0)):
            node.on_hand = ip
            add("push: обсяг замовлення", "(4.24)", f"Атланта, s = {s}, S = {S}, IP = {ip}",
                exp, push.order_qty(node, 0))

        pull_cfg = replace(self.cfg, pull=replace(self.cfg.pull, f=cases.PULL_HAND_F))
        pull = Pull(pull_cfg)
        for idx, exp in cases.PULL_HAND_BUFFERS.items():
            node = CentralWarehouse(0) if idx is None else Warehouse(idx, 0)
            pull.init_node(node, pull_cfg)
            bm = node.state["dbm"]
            add("pull: B₀, B_min", "(2.3), (4.26)–(4.27)", f"{_node_ua(idx)}, f = 1,2", exp, (bm.B, bm.B_min))

        add("push: розподіл при дефіциті", "(4.25)",
            f"q = (12; 20; 30; 40), запас ЦС {cases.ALLOC_PUSH_STOCK}",
            _vec(cases.ALLOC_PUSH_EXPECTED), _vec(push.allocate(dict(cases.ALLOC_PUSH_ORDERS),
                                                                cases.ALLOC_PUSH_STOCK, None)))
        for ip, stock, exp, note in ((cases.ALLOC_PULL_IP, cases.ALLOC_PULL_STOCK, cases.ALLOC_PULL_EXPECTED, ""),
                                     (cases.ALLOC_PULL_TIE_IP, cases.ALLOC_PULL_TIE_STOCK,
                                      cases.ALLOC_PULL_TIE_EXPECTED, ", рівне проникнення рег. 1 і 2")):
            regions = cases.pull_region_stubs(cases.ALLOC_PULL_B, ip)
            orders = {i: b - p for i, (b, p) in enumerate(zip(cases.ALLOC_PULL_B, ip))}
            add("pull: розподіл при дефіциті", "(4.31)",
                f"B = 100, IP = ({'; '.join(map(str, ip))}), запас ЦС {stock}{note}",
                _vec(exp), _vec(pull.allocate(orders, stock, regions)))

        def dbm():
            return BufferManager(cases.DBM_B, cases.DBM_B_MIN, cases.DBM_W, self.cfg.pull)

        bm, day = dbm(), None
        for d in range(1, cases.DBM_W + 1):
            bm.update(cases.DBM_RED)
            if day is None and bm.B != cases.DBM_B:
                day = d
        add("DBM: «too much red»", "(4.30)", "B = 300, W = 7, θ_R = 0,5, запас 50 (червона зона)",
            f"доба {cases.DBM_RED_DAY}, B = {cases.DBM_RED_B}", f"доба {day}, B = {bm.B}")
        bm, day = dbm(), None
        for d in range(1, 3 * cases.DBM_W):
            bm.update(cases.DBM_GREEN)
            if day is None and bm.B != cases.DBM_B:
                day = d
        add("DBM: «too much green»", "(4.30)", "B = 300, B_min = 150, k_G = 2, запас 250 (зелена зона)",
            f"доба {cases.DBM_GREEN_DAY}, B = {cases.DBM_GREEN_B}", f"доба {day}, B = {bm.B}")
        bm = dbm()
        zone = bm.zone(cases.DBM_ALLOWANCE_STOCK, cases.DBM_ALLOWANCE).value
        zone_ua = {"green": "зелена", "yellow": "жовта", "red": "червона"}
        add("DBM: зона ЦС за буфером у наявності", "(4.29), п. 4.5",
            "B = 300, A = 150, запас 60 (без A — червона)", "жовта", zone_ua[zone])
        return ("Правило", "Формула", "Значення змінних", "Очікуване", "Отримане", "Збіг"), rows

    # -- table 6.5 -------------------------------------------------------------------------------
    def limits_table(self):
        v, cfg = self.cfg.verify, self.cfg
        n = v.n0
        base = {p: self._summary(self.replicate(cfg, p, n, f"база {p}")) for p in POLICIES}
        specs = [
            ("push", "k = " + _num(v.k_high), with_theta(cfg, "push", v.k_high), "β → 1, Ī зростає",
             lambda s, b: s["beta"] > b["beta"] and s["beta"] > 0.999 and s["I_mean"] > b["I_mean"]),
            ("push", "k = " + _num(v.k_low), with_theta(cfg, "push", v.k_low), "β < β(k*), Ī менше",
             lambda s, b: s["beta"] < b["beta"] and s["I_mean"] < b["I_mean"]),
            ("pull", f"f = {_num(v.f_high)}, DBM вимкнено (B = B₀)",
             replace(with_theta(cfg, "pull", v.f_high), pull=replace(cfg.pull, f=v.f_high, dbm_enabled=False)),
             "β → 1, Ī зростає", lambda s, b: s["beta"] > 0.999 and s["I_mean"] > b["I_mean"]),
            ("pull", f"f = {_num(v.f_high)}, з DBM", with_theta(cfg, "pull", v.f_high),
             "DBM зменшує буфер до B_min, β ≈ β(f*)", lambda s, b: abs(s["beta"] - b["beta"]) < 0.01),
            ("zero", "замовлення q = 0", cfg, "β = 0: початковий запас продано до T_w",
             lambda s, b: s["beta"] == 0.0),
        ]
        for p in POLICIES:
            shifted = replace(cfg, leadtime=replace(cfg.leadtime, sea_shift=v.sea_shift))
            specs.append((p, f"морський транзит +{_num(v.sea_shift)} діб", shifted,
                          "Ī_tr зростає на ≈ λ·Δ (закон Літтла)", None))
            scaled = replace(cfg, demand=replace(cfg.demand, mu=tuple(m * v.demand_scale for m in cfg.demand.mu)))
            specs.append((p, f"попит ×{_num(v.demand_scale)}", scaled, "β майже не змінюється, Ī і Ī_tr ≈ ×2", None))
        header = ("Політика", "Зміна", "Очікувано", "β", "Ī, од.", "Ī_tr, од.", "Узгоджується")
        rows = [(NAME_UA[p], "базові параметри (θ*)", "–", _ci(base[p]["s_beta"], 4),
                 _ci(base[p]["s_I"], 0), _ci(base[p]["s_tr"], 0), "–") for p in POLICIES]
        for p, change, scfg, expect, check in specs:
            runs = self.replicate(scfg, p, n, f"{change} ({p})")
            s = self._summary(runs)
            b = base["push" if p == "zero" else p]
            if "транзит" in change:
                lam = sum(np.mean([r.sales_region for r in runs], axis=0))
                d_exp = lam * v.sea_shift
                d_got = s["I_tr"] - b["I_tr"]
                ok = abs(d_got - d_exp) <= 0.1 * d_exp
                expect = f"ΔĪ_tr ≈ {d_exp:,.0f}; отримано {d_got:,.0f}".replace(",", " ")
            elif "попит" in change:
                ratio = s["I_tr"] / b["I_tr"]
                ok = abs(s["beta"] - b["beta"]) < 0.02 and abs(ratio - v.demand_scale) < 0.1
                expect = f"β ≈ {b['beta']:.3f}; Ī_tr/Ī_tr,баз = {ratio:.2f}".replace(".", ",")
            else:
                ok = check(s, b)
            rows.append((NAME_UA[p], change, expect, _ci(s["s_beta"], 4), _ci(s["s_I"], 0), _ci(s["s_tr"], 0),
                         MATCH if ok else MISMATCH))
        return header, rows

    # -- Little's law (6.1) ----------------------------------------------------------------------
    def little_table(self):
        v, cfg = self.cfg.verify, self.cfg
        Lc = sample_Lc(Streams(cfg.random.base_seed, v.rep_offset + 10 ** 6), cfg.leadtime, v.n_Lc_samples)
        E_ceil = float(np.ceil(Lc).mean())
        E_Lr = [cfg.delivery.mean(i) for i in range(cfg.N)]
        header = ("Політика", "λ, од./добу", "E[⌈L_c⌉], діб", "Σ λ_i·E[L_r,i], од.",
                  "Оцінка λ·E[⌈L_c⌉] + Σ λ_i·E[L_r,i], од.", "Ī_tr з моделі, од.", "Відхилення")
        rows = []
        for p in POLICIES:
            runs = self.replicate(cfg, p, v.n0, f"Літтл ({p})")
            lam_i = np.mean([r.sales_region for r in runs], axis=0)
            lam = float(lam_i.sum())
            regional = float(np.dot(lam_i, E_Lr))
            estimate = lam * E_ceil + regional
            s = summarize(r.result.I_tr for r in runs)
            rows.append((p, _num(lam, 1), _num(E_ceil, 2), _num(regional, 0), _num(estimate, 0),
                         _ci(s, 0), _pct((s.mean - estimate) / estimate)))
        return header, rows, E_ceil

    # -- figure 6.2 ------------------------------------------------------------------------------
    def monotonicity(self):
        v, cfg = self.cfg.verify, self.cfg
        data = {}
        header = ("Політика", "θ", "β", "Ī, од.")
        rows = []
        for p, grid in (("push", v.k_grid), ("pull", v.f_grid)):
            pts = []
            for theta in grid:
                runs = self.replicate(with_theta(cfg, p, theta), p, v.n0, f"монотонність ({p})")
                sb = summarize(r.result.beta for r in runs)
                si = summarize(r.result.I_mean for r in runs)
                pts.append((theta, sb, si))
                rows.append((p, _num(theta, 2), _ci(sb, 4), _ci(si, 0)))
            data[p] = pts
        return header, rows, data

    # -- table 6.6 -------------------------------------------------------------------------------
    def replications_table(self):
        v, cfg = self.cfg.verify, self.cfg
        t = stats.t.ppf(0.5 + CONFIDENCE / 2, v.n0 - 1)
        header = ("Політика", "Критерій", "x̄ (n₀ = " + str(v.n0) + ")", "s", "ε", "n за (6.2)")
        rows, n_max, pilot = [], 1, {}
        for p in POLICIES:
            runs = self.replicate(cfg, p, v.n0, f"пілот n ({p})")
            pilot[p] = runs
            for metric, label, eps_abs in (("beta", "β", v.eps_beta), ("I_mean", "Ī, од.", None),
                                           ("I_tr", "Ī_tr, од.", None)):
                x = np.array([getattr(r.result, metric) for r in runs])
                m, s = float(x.mean()), float(x.std(ddof=1))
                eps = eps_abs if eps_abs is not None else v.eps_rel * m
                n = max(1, math.ceil((t * s / eps) ** 2))
                n_max = max(n_max, n)
                eps_txt = _num(eps, 3) if eps_abs is not None else f"{_pct(v.eps_rel)} = {_num(eps, 0)}"
                rows.append((p, label, _num(m, 4 if metric == "beta" else 0), _num(s, 4 if metric == "beta" else 0),
                             eps_txt, n))
        a = np.array([r.result.I_mean for r in pilot["push"]])
        b = np.array([r.result.I_mean for r in pilot["pull"]])
        crn = {"rho": float(np.corrcoef(a, b)[0, 1]), "var_paired": float(np.var(a - b, ddof=1)),
               "var_independent": float(np.var(a, ddof=1) + np.var(b, ddof=1))}
        return header, rows, n_max, crn

    # -- table 6.7 -------------------------------------------------------------------------------
    def intervals_table(self, n: int):
        header = ("Критерій", "push", "pull")
        res = {p: self.replicate(self.cfg, p, n, f"інтервали ({p})") for p in POLICIES}
        metrics = [("β", lambda r: r.beta, 4), ("Ī, од.", lambda r: r.I_mean, 0), ("Ī ЦС, од.", lambda r: r.I_cw, 0),
                   ("Ī_tr, од.", lambda r: r.I_tr, 0), ("втрачений попит, од.", lambda r: r.lost, 0)]
        rows = [(label, *(_ci(summarize(f(r.result) for r in res[p]), d) for p in POLICIES))
                for label, f, d in metrics]
        rows += [(f"β регіону {i + 1}", *(_ci(summarize(r.result.beta_region[i] for r in res[p]), 4)
                                          for p in POLICIES)) for i in range(self.cfg.N)]
        return header, rows

    # -- mutation tests --------------------------------------------------------------------------
    def mutation_table(self):
        cfg, day = self.cfg, self.cfg.verify.mutation_day
        cases_ = [("1 од. запасу регіону 1 без надходження", "(4.15), баланс регіону", _phantom_unit),
                  ("неврахований попит регіону 1", "(4.15), попит = продано + втрачено", _hide_demand),
                  ("неврахована 1 од. замовлення ЦС", "(4.16), баланс мережі", _hide_order),
                  ("відвантаження понад замовлення", "(4.14), обмеження розподілу", None)]
        header = ("Внесена помилка (доба " + str(day + 1) + ")", "Перевірка", "Виявлено на добі", "Збіг")
        rows = []
        for label, check, tamper in cases_:
            detected = _mutated_run(cfg, day, tamper)
            rows.append((label, check, "–" if detected is None else detected + 1,
                         MATCH if detected == day else MISMATCH))
        return header, rows

    # -- table 6.4 -------------------------------------------------------------------------------
    def invariants_table(self):
        header = ("Прогони", "Прогонів", "Перевірок (4.15)–(4.16)", "Перевірок (4.14)", "Діб із дефіцитом ЦС",
                  "Порушень")
        by_kind: dict[str, list[Run]] = {}
        for _, r in self.runs:
            by_kind.setdefault(NAME_UA[r.kind], []).append(r)
        rows = [(k, len(rs), sum(r.n_daily_checks for r in rs), sum(r.n_allocation_checks for r in rs),
                 sum(r.n_shortage_days for r in rs), 0) for k, rs in by_kind.items()]
        rows.append(("разом", sum(row[1] for row in rows), sum(row[2] for row in rows),
                     sum(row[3] for row in rows), sum(row[4] for row in rows), 0))
        return header, rows

    # -- helpers ---------------------------------------------------------------------------------
    @staticmethod
    def _summary(runs: list[Run]) -> dict:
        sb = summarize(r.result.beta for r in runs)
        si = summarize(r.result.I_mean for r in runs)
        st = summarize(r.result.I_tr for r in runs)
        return {"beta": sb.mean, "I_mean": si.mean, "I_tr": st.mean, "s_beta": sb, "s_I": si, "s_tr": st}


# -- mutation runs (module level so the tampering is explicit) -------------------------------------
def _phantom_unit(net):
    net.regions[0].on_hand += 1


def _hide_demand(net):
    net.regions[0].demand_total += 1


def _hide_order(net):
    net.cw.ordered -= 1


class _OverAllocating(Pull):
    """Pull (regions order daily) that ships one unit more than ordered from the mutation day on."""

    day: int = -1
    today: int = -1

    def order_qty(self, node, k):
        self.today = k
        return super().order_qty(node, k)

    def allocate(self, orders, cs_on_hand, regions):
        x = super().allocate(orders, cs_on_hand, regions)
        if self.today >= self.day and orders:
            i = next(iter(orders))
            x = {**x, i: orders[i] + 1}
        return x


def _mutated_run(cfg: Config, day: int, tamper) -> int | None:
    """Day (0-based) on which the run-time checker stopped the run, or None if it did not."""
    from ..model.phases import wait_until

    paths = build_inputs(cfg, Streams(cfg.random.base_seed, cfg.verify.rep_offset))
    if tamper is None:
        policy = _OverAllocating(cfg)
        policy.day = day
    else:
        policy = make_policy(cfg, "pull")
    env = simpy.Environment()
    net = build_network(env, cfg, policy, paths, check=True)
    if tamper is not None:
        def proc():
            yield wait_until(env, day, MUTATION_PHASE)
            tamper(net)
        env.process(proc())
    try:
        env.run(until=cfg.horizon.T)
    except InvariantError:
        return int(env.now)
    return None


# -- formatting -----------------------------------------------------------------------------------
def _num(x, digits: int = 2) -> str:
    if isinstance(x, (int, np.integer)) or (isinstance(x, float) and digits == 0):
        return f"{x:,.0f}".replace(",", " ")
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def _pct(x: float) -> str:
    return f"{100 * x:+.1f} %".replace(".", ",") if x < 0 or x > 0 else "0 %"


def _ci(s, digits: int) -> str:
    if math.isnan(s.half_width):
        return _num(s.mean, digits)
    return f"{_num(s.mean, digits)} ± {_num(s.half_width, digits)}"


def _fmt(x) -> str:
    if isinstance(x, tuple):
        return "(" + "; ".join(_fmt(v) for v in x) + ")"
    if isinstance(x, float):
        if x == int(x):
            return _num(int(x), 0)
        return f"{x:.4f}".rstrip("0").replace(".", ",")
    if isinstance(x, Fraction):
        return str(x)
    return str(x)


def _round(values) -> tuple:
    return tuple(round(v, 4) for v in values)


def _vec(x: dict) -> tuple:
    return tuple(int(x.get(i, 0)) for i in range(4))


def _node_ua(idx) -> str:
    return {None: "ЦС", 0: "Південна Флорида", 1: "Атланта"}[idx]
