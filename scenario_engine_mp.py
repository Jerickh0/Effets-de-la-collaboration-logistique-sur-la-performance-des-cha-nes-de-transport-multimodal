"""Extension multipériodique (délais différenciés) du moteur de scénarios.

Réutilise TEL QUEL le bloc transport de scenario_engine (file de priorité, c_u
hétérogènes, expected_cost_c / expected_n_trucks_c) — inchangé par construction dans
le multipériodique — et y ajoute le bloc inventaire de multiperiode.py (validé MC).

Benchmark de collaboration, cohérent des deux côtés (chacun internalise son couplage g) :

  NON-COLLAB : n firmes indépendantes. Firme i seule -> Q_i* multipériodique sur
               N(mu_i, sigma_i^2), stock propre S_i, coût = transport_i + inventaire_i.
  COLLAB     : pool. Q_c* via solve_Q_multiperiod_priority (file de priorité + g agrégé),
               stock mutualisé unique S_c sur N(mu_agg, sigma_agg^2).

Gain de mutualisation = transport (file de priorité) + inventaire (loi racine :
sqrt(sum sigma_i^2) < sum sigma_i).
"""

import numpy as np
import pandas as pd

from scenario_engine import (
    generate_scenario, sort_by_priority, validate_data,
    expected_cost_c, expected_n_trucks_c, expected_cost_nc,
    solve_normal_fast,
)
from multiperiode import (
    solve_Q_mono, solve_Q_multiperiod, solve_Q_multiperiod_priority,
    C_inv, _loss, _Phi,
)


# ---------------------------------------------------------------------------
# Transport mono-firme à un Q arbitraire (pour évaluer chaque firme à SON Q_i*)
# ---------------------------------------------------------------------------

def _transp_single(Q, mu, sigma, c_train, c_ph, c_truck):
    """Coût transport et nombre de camions d'UNE firme réservant Q (bloc inchangé)."""
    z = (Q - mu) / sigma
    E_over = sigma * _loss(z)              # E[(D-Q)^+]  = camions
    E_min = mu - E_over                    # E[min(D,Q)]
    cost = c_train * Q + c_ph * E_min + c_truck * E_over
    return cost, E_over


# ---------------------------------------------------------------------------
# Un scénario complet, version multipériodique
# ---------------------------------------------------------------------------

def run_full_scenario_mp(mus, sigmas, c_train, c_ph, c_truck, h, b,
                         scenario_id=0, seed=None, is_homogeneous=None):
    mus = np.asarray(mus, float); sigmas = np.asarray(sigmas, float)
    c_ph = np.asarray(c_ph, float); c_truck = np.asarray(c_truck, float)
    validate_data(mus, sigmas, c_train, c_ph, c_truck)

    ents = list(range(len(mus)))
    ents, mus, sigmas, c_ph, c_truck = sort_by_priority(ents, mus, sigmas, c_ph, c_truck)
    c_u = c_truck - c_train - c_ph

    fail = lambda reason: dict(scenario_id=scenario_id, is_homogeneous=is_homogeneous,
                               failed=True, failure_reason=reason, n_companies=len(mus))

    # ---- NON-COLLAB : chaque firme son multipériodique -------------------
    Q_nc = np.empty(len(mus)); transp_nc = np.empty(len(mus))
    inv_nc = np.empty(len(mus)); trucks_nc = np.empty(len(mus))
    for i in range(len(mus)):
        if c_u[i] <= 0:
            return fail(f"c_u<=0 firme {i}")
        try:
            Q_i = solve_Q_multiperiod(mus[i], sigmas[i], c_train, c_u[i], h, b)
        except ValueError as exc:
            return fail(f"Q_i firme {i}: {exc}")
        if Q_i <= 0:
            return fail(f"Q_i<=0 firme {i}")
        Q_nc[i] = Q_i
        transp_nc[i], trucks_nc[i] = _transp_single(Q_i, mus[i], sigmas[i],
                                                    c_train, c_ph[i], c_truck[i])
        inv_nc[i] = C_inv(Q_i, mus[i], sigmas[i], h, b)[0]

    cost_nc = float(transp_nc.sum() + inv_nc.sum())

    # ---- COLLAB : pool, Q_c multipériodique + stock mutualisé ------------
    mu_agg = float(mus.sum()); sigma_agg = float(np.sqrt((sigmas**2).sum()))
    mus_S = np.cumsum(mus); sig_S = np.sqrt(np.cumsum(sigmas**2)); gap = c_ph - c_truck
    try:
        Q_c, g_at, S_c = solve_Q_multiperiod_priority(
            mus_S, sig_S, c_train, gap, mu_agg, sigma_agg, h, b)
    except Exception as exc:
        return fail(str(exc))

    transp_c = expected_cost_c(Q_c, mus, sigmas, c_train, c_ph, c_truck, mode=1)[0]
    inv_c = C_inv(Q_c, mu_agg, sigma_agg, h, b, S=S_c)[0]
    trucks_c = expected_n_trucks_c(Q_c, mus, sigmas)
    cost_c = float(transp_c + inv_c)

    tot_trucks_nc = float(trucks_nc.sum()); tot_trucks_c = float(trucks_c.sum())
    return dict(
        scenario_id=scenario_id, is_homogeneous=is_homogeneous,
        failed=False, failure_reason=None, n_companies=len(mus),
        pooling_ratio=sigma_agg / sigmas.sum(),
        mean_CR=float((c_u/(c_u+c_train)).mean()),
        Q_c=Q_c, S_c=S_c, g=g_at,
        # coûts
        tot_cost_nc=cost_nc, tot_cost_c=cost_c,
        transp_nc=float(transp_nc.sum()), inv_nc=float(inv_nc.sum()),
        transp_c=float(transp_c), inv_c=float(inv_c),
        cost_gain_pct=100 * (cost_nc - cost_c) / cost_nc,
        transp_gain_pct=100 * (transp_nc.sum() - transp_c) / transp_nc.sum(),
        inv_gain_pct=100 * (inv_nc.sum() - inv_c) / inv_nc.sum(),
        # camions
        tot_trucks_nc=tot_trucks_nc, tot_trucks_c=tot_trucks_c,
        truck_reduction_pct=100 * (tot_trucks_nc - tot_trucks_c) / tot_trucks_nc,
        holds=bool(cost_c < cost_nc),
    )


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------

def run_batch_mp(n_scenarios, seed, h, b, k_range=(2, 6), homogeneous_prob=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(n_scenarios):
        is_homo = bool(rng.random() < homogeneous_prob)
        mus, sigmas, c_train, c_ph, c_truck = generate_scenario(rng, k_range=k_range,
                                                                homogeneous=is_homo)
        rows.append(run_full_scenario_mp(mus, sigmas, c_train, c_ph, c_truck, h, b,
                                         scenario_id=sid, seed=seed, is_homogeneous=is_homo))
    return pd.DataFrame(rows)


def summarise(df):
    ok = df[~df["failed"]].copy()
    n = len(df); nf = int(df["failed"].sum())
    print(f"scénarios : {n}   échecs : {nf} ({100*nf/n:.2f}%)   valides : {len(ok)}")
    print(f"P(holds)  = {100*ok['holds'].mean():.2f}%   "
          f"(collab <= non-collab en coût total)")
    print(f"gain de coût moyen        : {ok['cost_gain_pct'].mean():.3f}%  "
          f"(médiane {ok['cost_gain_pct'].median():.3f}%)")
    print(f"  dont transport          : {ok['transp_gain_pct'].mean():.3f}%")
    print(f"  dont inventaire         : {ok['inv_gain_pct'].mean():.3f}%")
    print(f"réduction camions moyenne : {ok['truck_reduction_pct'].mean():.3f}%  "
          f"(réduction dans {100*(ok['truck_reduction_pct']>0).mean():.1f}% des cas)")
    print(f"g moyen (couplage)        : {ok['g'].mean():.4f}")
    return ok


if __name__ == "__main__":
    import time
    h, b = 20.0, 180.0
    t0 = time.perf_counter()
    df = run_batch_mp(2000, seed=42, h=h, b=b, homogeneous_prob=0.0)
    dt = time.perf_counter() - t0
    print(f"[bench] run_batch_mp(2000) : {dt:.2f}s  ({1000*dt/2000:.2f} ms/scénario)\n")
    ok = summarise(df)
