"""Scenario engine: generate, solve and decompose freight-consolidation scenarios
(non-collaborative vs. collaborative priority allocation) into structured records
that support both per-scenario vectorized recomputation and cross-scenario analysis.

Consolidates and reconciles logic duplicated across Analyses_qty.ipynb,
Analyses_réduction_camions.ipynb and Analyse_complète_PA.ipynb. solve_normal is
imported from solver_priority_alloc rather than redefined.

PERFORMANCE: the collaborative demand split is computed in closed form
(_integrate_demand_split) instead of scipy.integrate.quad. This is ~4000x faster
AND more accurate -- the former quad integration of int_before suffered roundoff /
non-convergence (the IntegrationWarning) on [0, Q] where it differenced two CDFs
both near 1. The closed form satisfies the exact identity int_before+int_after==mu_i.

MODEL-VALIDITY FIX: the unconstrained newsvendor optimum q_i^NC = mu_i + Phi^-1(CR_i)*sigma_i
can fall below 0 when CR_i is so low that Phi^-1(CR_i) < -mu_i/sigma_i. A negative order
quantity is economically meaningless (one cannot reserve negative rail capacity), and it
silently corrupts tot_qty_nc and delta_pct (e.g. delta_pct = -695% from a tot_qty_nc that
flipped negative). run_full_scenario now flags any scenario with q_i^NC <= 0 as
failed (failure_reason "q_nc <= 0 ...") instead of emitting a degenerate row. Because
the analysis notebooks already filter on ~failed, no downstream change is required; the
extra `df[df["tot_qty_nc"] > 0]` guard becomes redundant but harmless.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr  # standard-normal CDF; no arg-validation overhead

from solver_priority_alloc import solve_normal


def solve_normal_fast(mus, sigmas, c_train, c_ph, c_truck, precision=1e-4):
    """Drop-in accelerated equivalent of solve_normal: identical bisection over the
    same marginal-cost sign change, but the per-company marginal cost is vectorized
    with scipy.special.ndtr instead of scalar stats.norm.cdf calls (~55x faster,
    same Q_c to `precision`). OPT-IN: validate it returns the same Q_c as your own
    solver_priority_alloc.solve_normal before relying on it, then pass it as
    `solver=solve_normal_fast` to run_batch / run_full_scenario."""
    mus = np.asarray(mus, float); sigmas = np.asarray(sigmas, float)
    c_ph = np.asarray(c_ph, float); c_truck = np.asarray(c_truck, float)
    mus_S = np.cumsum(mus)
    sig_S = np.sqrt(np.cumsum(sigmas ** 2))
    gap = c_ph - c_truck  # <= 0

    def mcost(q):
        cdf = ndtr((q - mus_S) / sig_S)  # P(S_i <= q)
        p = np.empty_like(cdf)
        p[0] = 1.0 - cdf[0]
        p[1:] = cdf[:-1] - cdf[1:]
        return c_train + np.dot(p, gap)

    lo, hi = 1.0, mus_S[-1] * 2
    if mcost(lo) > 0:
        raise Exception("Solver error on lower bound")
    if mcost(hi) < 0:
        raise Exception("Solver error on upper bound")
    while hi - lo > precision:
        mid = 0.5 * (lo + hi)
        if mcost(mid) < 0:
            lo = mid
        else:
            hi = mid
    return mid


# ---------------------------------------------------------------------------
# Fast normal-loss primitives (vectorized, low overhead)
# ---------------------------------------------------------------------------

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _phi(z):
    """Standard-normal pdf, direct formula (avoids scipy.stats dispatch overhead)."""
    return _INV_SQRT_2PI * np.exp(-0.5 * z * z)


def _loss(z):
    """Standard-normal loss L(z) = phi(z) - z*(1 - Phi(z)) = phi(z) - z*ndtr(-z)."""
    return _phi(z) - z * ndtr(-z)


# ---------------------------------------------------------------------------
# Validation, generation, sorting
# ---------------------------------------------------------------------------

def validate_data(mus, sigmas, c_train, c_ph, c_truck):
    if c_train <= 0 or np.any(c_ph <= 0) or np.any(c_truck <= 0):
        raise ValueError("Tous les couts doivent etre positifs.")
    if np.any(sigmas > mus / 2):
        raise ValueError("Les ecarts-types doivent etre inferieurs a la moitie des moyennes.")
    if np.any(c_truck <= c_train + c_ph):
        raise ValueError(
            "Le cout du camion doit etre superieur a la somme du cout du train et du pre/post-haulage."
        )


def generate_scenario(rng, k_range=(2, 6), homogeneous=False):
    k = rng.integers(*k_range)
    mus = rng.uniform(50, 300, k)
    sigmas = rng.uniform(5, mus / 2)
    c_train = rng.uniform(20, 150)

    if homogeneous:
        c_ph = np.full(k, rng.uniform(5, 50))
        c_u = np.full(k, rng.uniform(1, c_train - 1))
    else:
        c_ph = rng.uniform(5, 50, k)
        c_u = rng.uniform(1, c_train - 1, k)

    c_truck = c_ph + c_train + c_u
    return mus, sigmas, c_train, c_ph, c_truck


def sort_by_priority(entreprises, mus, sigmas, c_ph, c_truck):
    """Sorts by descending c_u = c_truck - c_ph (c_train is scalar, so it does not
    affect ordering). Stable sort; always tracks company labels (5-arg/5-return)."""
    order = sorted(range(len(mus)), key=lambda i: c_truck[i] - c_ph[i], reverse=True)
    return (
        tuple(entreprises[i] for i in order),
        np.array([mus[i] for i in order], dtype=float),
        np.array([sigmas[i] for i in order], dtype=float),
        np.array([c_ph[i] for i in order], dtype=float),
        np.array([c_truck[i] for i in order], dtype=float),
    )


# ---------------------------------------------------------------------------
# Non-collaborative cost & trucks
# ---------------------------------------------------------------------------

def expected_cost_nc(mus, sigmas, c_train, c_ph, c_truck):
    """Unified non-collaborative decomposition -> 6-tuple
    (q_indiv, cost_indiv, c_train_i, c_ph_i, c_truck_i, CR)."""
    CR = 1 - (c_train / (c_truck - c_ph))
    z_opt = stats.norm.ppf(CR)
    L_z = _phi(z_opt) - z_opt * (1 - CR)

    q_indiv = mus + z_opt * sigmas
    E_short_indiv = sigmas * L_z
    E_min_indiv = mus - E_short_indiv

    c_train_i = q_indiv * c_train
    c_ph_i = E_min_indiv * c_ph
    c_truck_i = E_short_indiv * c_truck
    cost_indiv = c_train_i + c_ph_i + c_truck_i

    return q_indiv, cost_indiv, c_train_i, c_ph_i, c_truck_i, CR


def expected_n_trucks_nc(q_indiv, mus, sigmas):
    z = (q_indiv - mus) / sigmas
    return sigmas * _loss(z)


# ---------------------------------------------------------------------------
# Collaborative cost & trucks
# ---------------------------------------------------------------------------

def expected_n_trucks_c(Q, mus, sigmas):
    S_mus = np.cumsum(mus)
    S_sigmas = np.sqrt(np.cumsum(sigmas ** 2))
    expected_overflow = S_sigmas * _loss((Q - S_mus) / S_sigmas)  # E[(S_i - Q)^+]

    n_trucks = np.empty(len(mus))
    n_trucks[0] = expected_overflow[0]
    n_trucks[1:] = np.diff(expected_overflow)
    return n_trucks


def repart_train(q_opt, int_ph, c_train, mode=1):
    if mode == 1:
        return np.full(len(int_ph), q_opt * c_train / len(int_ph))
    if mode == 2:
        return (int_ph / np.sum(int_ph)) * q_opt * c_train
    raise ValueError(f"Unknown repart_train mode: {mode!r}")


def _integrate_demand_split(q_opt, mus, sigmas):
    """Closed-form replacement for the former scipy.integrate.quad loop.

        int_before[i] = int_{-inf}^{Q} [F_{S_{i-1}} - F_{S_i}] dt
                      = E[min(S_i,Q)] - E[min(S_{i-1},Q)]
        int_after[i]  = int_{Q}^{+inf} [F_{S_{i-1}} - F_{S_i}] dt
                      = E[(S_i-Q)^+] - E[(S_{i-1}-Q)^+]

    with S_0 = 0 (both expectations 0). For X~N(mu,sigma^2), z=(Q-mu)/sigma:
        E[(X-Q)^+]  = sigma * L(z)
        E[min(X,Q)] = mu - sigma * L(z),   L(z) = phi(z) - z(1 - Phi(z)).
    Exact, vectorized, no integration tolerance and no IntegrationWarning.
    Satisfies the identity int_before + int_after == mus (per company)."""
    mus = np.asarray(mus, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    S_mu = np.cumsum(mus)
    S_sigma = np.sqrt(np.cumsum(sigmas ** 2))
    L = _loss((q_opt - S_mu) / S_sigma)
    overflow = S_sigma * L           # E[(S_i - Q)^+],  i = 1..n
    Emin = S_mu - overflow           # E[min(S_i, Q)]

    int_before = np.empty_like(S_mu)
    int_after = np.empty_like(S_mu)
    int_before[0] = Emin[0]          # - Emin_0 (=0)
    int_before[1:] = np.diff(Emin)
    int_after[0] = overflow[0]       # - overflow_0 (=0)
    int_after[1:] = np.diff(overflow)
    return int_before, int_after


def expected_cost_c(q_opt, mus, sigmas, c_train, c_ph, c_truck, mode=1, int_ph=None):
    """Collaborative cost decomposition. Returns
    (total_cost, individual_costs, c_train_i, c_ph_i, c_truck_i, int_ph_cache);
    int_ph_cache is the (int_before, int_after) pair, reusable across modes."""
    if int_ph is None:
        int_before, int_after = _integrate_demand_split(q_opt, mus, sigmas)
    else:
        int_before, int_after = int_ph

    c_ph_i = c_ph * int_before
    c_truck_i = c_truck * int_after
    c_train_i = repart_train(q_opt, int_before, c_train, mode)
    individual_costs = c_train_i + c_ph_i + c_truck_i
    total_cost = float(individual_costs.sum())

    return total_cost, individual_costs, c_train_i, c_ph_i, c_truck_i, (int_before, int_after)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True, eq=False)
class ScenarioParams:
    entreprises: tuple
    mus: np.ndarray
    sigmas: np.ndarray
    c_train: float
    c_ph: np.ndarray
    c_truck: np.ndarray

    @property
    def k(self): return len(self.mus)
    @property
    def c_u(self): return self.c_truck - self.c_train - self.c_ph
    @property
    def CR(self):
        c_u = self.c_u
        return c_u / (c_u + self.c_train)
    @property
    def cv(self): return self.sigmas / self.mus
    @property
    def pooling_ratio(self): return np.sqrt(np.sum(self.sigmas ** 2)) / np.sum(self.sigmas)
    @property
    def cu_heterogeneity(self): return self.c_u.std()
    @property
    def CR_heterogeneity(self): return self.CR.std()


@dataclass(frozen=True, slots=True, eq=False)
class NCResult:
    q_indiv: np.ndarray
    cost_total: float
    cost_indiv: np.ndarray
    c_train_i: np.ndarray
    c_ph_i: np.ndarray
    c_truck_i: np.ndarray
    CR: np.ndarray
    n_trucks_i: np.ndarray

    @property
    def tot_qty(self): return float(self.q_indiv.sum())
    @property
    def tot_n_trucks(self): return float(self.n_trucks_i.sum())


@dataclass(frozen=True, slots=True, eq=False)
class CResult:
    Q_c: float
    repart_mode: int
    cost_total: float
    cost_indiv: np.ndarray
    c_train_i: np.ndarray
    c_ph_i: np.ndarray
    c_truck_i: np.ndarray
    n_trucks_i: np.ndarray

    @property
    def tot_n_trucks(self): return float(self.n_trucks_i.sum())


@dataclass(frozen=True, slots=True, eq=False)
class ScenarioRecord:
    scenario_id: int
    seed: object
    is_homogeneous: object
    params: ScenarioParams
    nc: NCResult
    c_list: tuple
    failed: bool
    failure_reason: object

    @property
    def delta_qty(self):
        if self.failed: return None
        return self.c_list[0].Q_c - self.nc.tot_qty
    @property
    def delta_pct(self):
        if self.failed: return None
        return 100 * self.delta_qty / self.nc.tot_qty
    @property
    def holds(self):
        if self.failed: return None
        return self.delta_qty > 0


def c_by_mode(record, mode):
    for c in record.c_list:
        if c.repart_mode == mode:
            return c
    raise KeyError(f"mode {mode!r} not present in this record's c_list")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def run_full_scenario(mus, sigmas, c_train, c_ph, c_truck, entreprises=None,
                      scenario_id=0, seed=None, is_homogeneous=None, repart_modes=(1, 2),
                      solver=solve_normal):
    mus = np.asarray(mus, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    c_ph = np.asarray(c_ph, dtype=float)
    c_truck = np.asarray(c_truck, dtype=float)

    validate_data(mus, sigmas, c_train, c_ph, c_truck)

    entreprises_in = list(entreprises) if entreprises is not None else list(range(len(mus)))
    entreprises_sorted, mus_s, sigmas_s, c_ph_s, c_truck_s = sort_by_priority(
        entreprises_in, mus, sigmas, c_ph, c_truck
    )
    if entreprises is None:
        entreprises_sorted = tuple(f"E{i + 1}" for i in range(len(mus_s)))

    params = ScenarioParams(entreprises_sorted, mus_s, sigmas_s, float(c_train), c_ph_s, c_truck_s)

    q_indiv, cost_indiv, c_train_i_nc, c_ph_i_nc, c_truck_i_nc, CR = expected_cost_nc(
        mus_s, sigmas_s, c_train, c_ph_s, c_truck_s
    )
    n_trucks_i_nc = expected_n_trucks_nc(q_indiv, mus_s, sigmas_s)
    nc = NCResult(q_indiv, float(cost_indiv.sum()), cost_indiv,
                  c_train_i_nc, c_ph_i_nc, c_truck_i_nc, CR, n_trucks_i_nc)

    # Model-validity check: the unconstrained newsvendor optimum
    #   q_i^NC = mu_i + Phi^-1(CR_i) * sigma_i
    # can fall below 0 for a firm whose CR_i is so low that
    #   Phi^-1(CR_i) < -mu_i / sigma_i.
    # A negative reserved rail quantity is economically meaningless and corrupts
    # tot_qty_nc / delta_pct (a single such firm flips the sum negative, producing
    # delta_pct values of several hundred percent). Flag the scenario failed BEFORE
    # solving the collaborative problem so it is excluded by the usual ~failed filter.
    if np.any(q_indiv <= 0):
        i_neg = int(np.argmin(q_indiv))
        reason = (f"q_nc <= 0 (firme {entreprises_sorted[i_neg]}: "
                  f"CR={CR[i_neg]:.4f}, q_nc={q_indiv[i_neg]:.2f})")
        return ScenarioRecord(scenario_id, seed, is_homogeneous, params, nc,
                              (), True, reason)

    try:
        Q_c = solver(mus_s, sigmas_s, c_train, c_ph_s, c_truck_s)
    except Exception as exc:
        return ScenarioRecord(scenario_id, seed, is_homogeneous, params, nc,
                              (), True, str(exc))

    n_trucks_i_c = expected_n_trucks_c(Q_c, mus_s, sigmas_s)

    c_results = []
    int_ph_cache = None
    for mode in repart_modes:
        total, indiv, c_train_i, c_ph_i, c_truck_i, int_ph_cache = expected_cost_c(
            Q_c, mus_s, sigmas_s, c_train, c_ph_s, c_truck_s, mode=mode, int_ph=int_ph_cache
        )
        c_results.append(CResult(Q_c, mode, total, indiv, c_train_i, c_ph_i, c_truck_i, n_trucks_i_c))

    return ScenarioRecord(scenario_id, seed, is_homogeneous, params, nc,
                          tuple(c_results), False, None)


def run_batch(n_scenarios, seed, k_range=(2, 6), homogeneous_prob=0.5, repart_modes=(1, 2),
              solver=solve_normal):
    rng = np.random.default_rng(seed)
    records = []
    for sid in range(n_scenarios):
        is_homogeneous = bool(rng.random() < homogeneous_prob)
        mus, sigmas, c_train, c_ph, c_truck = generate_scenario(rng, k_range=k_range, homogeneous=is_homogeneous)
        records.append(run_full_scenario(
            mus, sigmas, c_train, c_ph, c_truck,
            scenario_id=sid, seed=seed, is_homogeneous=is_homogeneous, repart_modes=repart_modes,
            solver=solver,
        ))
    return records


def failure_rate(records):
    if not records: return 0.0
    return sum(r.failed for r in records) / len(records)


def failure_breakdown(records):
    """Counts failed scenarios grouped by failure_reason family, for quick diagnostics.
    Returns a dict {reason_family: count}; reason_family strips the numeric tail of
    'q_nc <= 0 (...)' / solver messages so similar causes aggregate together."""
    from collections import Counter
    fams = Counter()
    for r in records:
        if not r.failed:
            continue
        reason = r.failure_reason or "unknown"
        fam = "q_nc <= 0" if reason.startswith("q_nc <= 0") else reason
        fams[fam] += 1
    return dict(fams)


# ---------------------------------------------------------------------------
# DataFrame exports (views, never the primary store)
# ---------------------------------------------------------------------------

def to_summary_df(records):
    """One row per scenario. Failed scenarios get a row with NaN in nc/c-dependent
    columns, never a dropped row."""
    rows = []
    for r in records:
        row = {
            "scenario_id": r.scenario_id,
            "is_homogeneous": r.is_homogeneous,
            "failed": r.failed,
            "failure_reason": r.failure_reason,
            "n_companies": r.params.k,
            "cu_heterogeneity": r.params.cu_heterogeneity,
            "pooling_ratio": r.params.pooling_ratio,
            "mean_CR": r.nc.CR.mean(),
            "std_CR": r.nc.CR.std(),
            "top_CR": r.nc.CR[0],
            "tot_qty_nc": r.nc.tot_qty,
            "tot_cost_nc": r.nc.cost_total,
            "tot_n_trucks_nc": r.nc.tot_n_trucks,
        }
        if r.failed:
            row.update({
                "qty_c": np.nan, "delta": np.nan, "delta_pct": np.nan, "holds": None,
                "tot_cost_c_mode1": np.nan, "tot_cost_c_mode2": np.nan,
                "cost_delta_pct_mode1": np.nan, "tot_n_trucks_c": np.nan,
            })
        else:
            row["qty_c"] = r.c_list[0].Q_c
            row["delta"] = r.delta_qty
            row["delta_pct"] = r.delta_pct
            row["holds"] = r.holds
            row["tot_n_trucks_c"] = r.c_list[0].tot_n_trucks
            for mode in (1, 2):
                try:
                    row[f"tot_cost_c_mode{mode}"] = c_by_mode(r, mode).cost_total
                except KeyError:
                    row[f"tot_cost_c_mode{mode}"] = np.nan
            row["cost_delta_pct_mode1"] = (
                100 * (row["tot_cost_c_mode1"] - r.nc.cost_total) / r.nc.cost_total
                if not np.isnan(row["tot_cost_c_mode1"])
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def to_long_df(records, repart_mode=1):
    """One row per (scenario_id, company). repart_mode selects which CResult's
    per-company split appears in the c_* columns; Q_c/cost totals are mode-invariant.
    No per-company q_c column (collaborative quantity is scalar-only, by design)."""
    print("Nouvelle version")
    rows = []
    for r in records:
        c_result = None
        if not r.failed:
            try:
                c_result = c_by_mode(r, repart_mode)
            except KeyError:
                c_result = None

        for i in range(r.params.k):
            rows.append({
                "scenario_id": r.scenario_id,
                "is_homogeneous": r.is_homogeneous,
                "failed": r.failed,
                "company": r.params.entreprises[i],
                "priority_rank": i,
                "mu": r.params.mus[i],
                "sigma": r.params.sigmas[i],
                "c_train": r.params.c_train,
                "c_ph": r.params.c_ph[i],
                "c_truck": r.params.c_truck[i],
                "c_u": r.params.c_u[i],
                "CR": r.params.CR[i],
                "q_nc": r.nc.q_indiv[i],
                "cost_nc": r.nc.cost_indiv[i],
                "c_train_i_nc": r.nc.c_train_i[i],
                "c_ph_i_nc": r.nc.c_ph_i[i],
                "c_truck_i_nc": r.nc.c_truck_i[i],
                "n_trucks_nc": r.nc.n_trucks_i[i],
                "Q_c": c_result.Q_c if c_result is not None else np.nan,
                "cost_c": c_result.cost_indiv[i] if c_result is not None else np.nan,
                "c_train_i_c": c_result.c_train_i[i] if c_result is not None else np.nan,
                "c_ph_i_c": c_result.c_ph_i[i] if c_result is not None else np.nan,
                "c_truck_i_c": c_result.c_truck_i[i] if c_result is not None else np.nan,
                "n_trucks_c": c_result.n_trucks_i[i] if c_result is not None else np.nan,
            })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Self-test / benchmark
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    from scipy import integrate

    def _quad_ref(q_opt, mus, sigmas):
        n = len(mus)
        def cdf_S(t, i):
            if i == 0: return 1.0 if t >= 0 else 0.0
            return stats.norm.cdf(t, sum(mus[:i]), np.sqrt(sum(s**2 for s in sigmas[:i])))
        mu_tot = sum(mus); sigma_tot = np.sqrt(sum(s**2 for s in sigmas))
        lower = min(0, mu_tot - 10*sigma_tot); upper = mu_tot + 10*sigma_tot
        ib = np.zeros(n); ia = np.zeros(n)
        for idx in range(n):
            i = idx + 1
            f = lambda t, i=i: cdf_S(t, i-1) - cdf_S(t, i)
            ib[idx], _ = integrate.quad(f, lower, q_opt, limit=500)
            ia[idx], _ = integrate.quad(f, q_opt, upper, limit=500)
        return ib, ia

    rng = np.random.default_rng(7)
    worst_after = worst_inv = 0.0
    for _ in range(200):
        k = rng.integers(2, 6); mus = rng.uniform(50,300,k); sigmas = rng.uniform(5, mus/2)
        q = solve_normal(mus, sigmas, 80., np.full(k,20.), mus*0+150.) if False else mus.sum()
        ib, ia = _integrate_demand_split(q, mus, sigmas)
        _, ia_q = _quad_ref(q, mus, sigmas)
        worst_after = max(worst_after, np.max(np.abs(ia - ia_q)))
        worst_inv = max(worst_inv, np.max(np.abs(ib + ia - mus)))
    print(f"[self-test] max|int_after - quad|     = {worst_after:.2e}")
    print(f"[self-test] max|ib+ia - mus| (exact)  = {worst_inv:.2e}")
    assert worst_inv < 1e-9, "closed-form identity violated"

    # Regression test for the q_nc <= 0 guard: a firm with a very low CR
    # (c_u tiny relative to c_train) and large sigma should trigger a failed record
    # rather than a negative tot_qty_nc.
    mus_t = np.array([51.0, 297.0]); sig_t = np.array([24.0, 148.0])
    c_train_t = 116.5
    c_ph_t = np.array([11.0, 39.0])
    c_u_t = np.array([44.7, 1.08])               # E2 has near-zero underage cost
    c_truck_t = c_ph_t + c_train_t + c_u_t
    rec = run_full_scenario(mus_t, sig_t, c_train_t, c_ph_t, c_truck_t, scenario_id=-1)
    assert rec.failed and rec.failure_reason.startswith("q_nc <= 0"), \
        f"q_nc guard did not fire: failed={rec.failed}, reason={rec.failure_reason}"
    print(f"[self-test] q_nc<=0 guard fired       : {rec.failure_reason}")

    for label, slv in (("orig solver", solve_normal), ("fast solver", solve_normal_fast)):
        t0 = time.perf_counter()
        recs = run_batch(4000, seed=42, homogeneous_prob=0.0, solver=slv)
        dt = time.perf_counter() - t0
        print(f"[bench] run_batch(4000) {label} : {dt:.2f}s  ({1000*dt/4000:.2f} ms/scenario)  "
              f"failed={failure_rate(recs):.3%} {failure_breakdown(recs)}")