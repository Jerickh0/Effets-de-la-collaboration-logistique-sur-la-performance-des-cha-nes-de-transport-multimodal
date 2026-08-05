"""Standalone regression/invariant checks for scenario_engine.py.

No pytest dependency (none declared in requirements.txt): plain asserts grouped
into named check functions, run from __main__, printing PASS/FAIL and exiting
non-zero on failure.
"""

import sys

import numpy as np

from scenario_engine import (
    c_by_mode,
    failure_rate,
    run_batch,
    run_full_scenario,
    to_long_df,
    to_summary_df,
)

# ---------------------------------------------------------------------------
# 4-company validation fixture (Analyse_complète_PA.ipynb), numerically
# reconfirmed against the live notebook before writing this plan.
# ---------------------------------------------------------------------------

ENTREPRISES = ["A", "B", "C", "D"]
MUS = np.array([100, 110, 150, 200])
SIGMAS = np.array([40, 35, 40, 10])
C_TRAIN = 100
C_PH = np.array([15, 25, 10, 30])
C_TRUCK = np.array([190, 170, 200, 140])

EXPECTED_ENTREPRISES_SORTED = ("C", "A", "B", "D")
EXPECTED_Q_INDIV = np.array([147.3595275, 92.79950521, 92.67943928, 186.64822264])
EXPECTED_COST_INDIV = np.array([19525.36254655, 14247.71426367, 15541.29400717, 26179.96765352])
EXPECTED_TOT_QTY_NC = 519.486694627167
EXPECTED_TOT_COST_NC = 75494.33847090758
EXPECTED_N_TRUCKS_NC = np.array([17.31268314, 19.81579282, 24.29896607, 13.774049])
EXPECTED_TOT_N_TRUCKS_NC = 75.20149101667616
EXPECTED_Q_C = 475.34497624635696
EXPECTED_DELTA_PCT = -8.497179780993305
EXPECTED_COST_C_TOTAL = 69003.48
EXPECTED_COST_INDIV_C_MODE1 = np.array([13383.62, 13383.70, 14795.87, 27440.29])
EXPECTED_COST_INDIV_C_MODE2 = np.array([16606.24, 11570.86, 13877.47, 26948.91])


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    return condition


def check_fixture():
    print("\n-- 4-company validation fixture --")
    failures = 0

    record = run_full_scenario(MUS, SIGMAS, C_TRAIN, C_PH, C_TRUCK, entreprises=ENTREPRISES, scenario_id=0)

    failures += not check(
        "entreprises sorted == ('C','A','B','D')",
        record.params.entreprises == EXPECTED_ENTREPRISES_SORTED,
    )
    failures += not check(
        "q_indiv matches reference",
        np.allclose(record.nc.q_indiv, EXPECTED_Q_INDIV, atol=1e-5),
    )
    failures += not check(
        "cost_indiv (nc) matches reference",
        np.allclose(record.nc.cost_indiv, EXPECTED_COST_INDIV, atol=1e-3),
    )
    failures += not check(
        "tot_qty_nc matches reference",
        np.isclose(record.nc.tot_qty, EXPECTED_TOT_QTY_NC),
    )
    failures += not check(
        "tot_cost_nc matches reference",
        np.isclose(record.nc.cost_total, EXPECTED_TOT_COST_NC),
    )
    failures += not check(
        "n_trucks_i (nc) matches reference",
        np.allclose(record.nc.n_trucks_i, EXPECTED_N_TRUCKS_NC, atol=1e-5),
    )
    failures += not check(
        "tot_n_trucks_nc matches reference",
        np.isclose(record.nc.tot_n_trucks, EXPECTED_TOT_N_TRUCKS_NC),
    )
    failures += not check("scenario did not fail", not record.failed)

    if not record.failed:
        failures += not check(
            "Q_c matches reference (mode 1)",
            np.isclose(c_by_mode(record, 1).Q_c, EXPECTED_Q_C),
        )
        failures += not check(
            "Q_c identical across modes 1 and 2",
            np.isclose(c_by_mode(record, 1).Q_c, c_by_mode(record, 2).Q_c),
        )
        failures += not check(
            "delta_pct matches reference",
            np.isclose(record.delta_pct, EXPECTED_DELTA_PCT, atol=1e-4),
        )
        failures += not check(
            "collaborative total cost matches reference (mode 1)",
            np.isclose(c_by_mode(record, 1).cost_total, EXPECTED_COST_C_TOTAL, atol=0.01),
        )
        failures += not check(
            "collaborative total cost matches reference (mode 2)",
            np.isclose(c_by_mode(record, 2).cost_total, EXPECTED_COST_C_TOTAL, atol=0.01),
        )
        failures += not check(
            "per-company collaborative cost matches reference (mode 1)",
            np.allclose(c_by_mode(record, 1).cost_indiv, EXPECTED_COST_INDIV_C_MODE1, atol=0.01),
        )
        failures += not check(
            "per-company collaborative cost matches reference (mode 2)",
            np.allclose(c_by_mode(record, 2).cost_indiv, EXPECTED_COST_INDIV_C_MODE2, atol=0.01),
        )

    return failures, record


def check_invariants(records, label):
    print(f"\n-- Invariant checks ({label}) --")
    failures = 0

    for r in records:
        nc = r.nc
        failures += not check(
            f"[{r.scenario_id}] nc cost decomposition identity",
            np.allclose(nc.c_train_i + nc.c_ph_i + nc.c_truck_i, nc.cost_indiv),
        )
        failures += not check(
            f"[{r.scenario_id}] nc cost_indiv sums to cost_total",
            np.isclose(nc.cost_indiv.sum(), nc.cost_total),
        )
        failures += not check(
            f"[{r.scenario_id}] tot_qty_nc == q_indiv.sum()",
            np.isclose(nc.tot_qty, nc.q_indiv.sum()),
        )
        failures += not check(
            f"[{r.scenario_id}] nc truck counts >= -1e-9 (float tolerance)",
            np.all(nc.n_trucks_i >= -1e-9),
        )
        failures += not check(
            f"[{r.scenario_id}] nc total trucks finite and >= -1e-9",
            np.isfinite(nc.tot_n_trucks) and nc.tot_n_trucks >= -1e-9,
        )
        failures += not check(
            f"[{r.scenario_id}] c_u non-increasing after sort",
            np.all(np.diff(r.params.c_u) <= 1e-9),
        )
        failures += not check(
            f"[{r.scenario_id}] failed <=> empty c_list",
            r.failed == (len(r.c_list) == 0),
        )
        failures += not check(
            f"[{r.scenario_id}] failure_reason set iff failed",
            (r.failure_reason is not None) == r.failed,
        )

        for cr in r.c_list:
            failures += not check(
                f"[{r.scenario_id}] c cost decomposition identity (mode {cr.repart_mode})",
                np.allclose(cr.c_train_i + cr.c_ph_i + cr.c_truck_i, cr.cost_indiv),
            )
            failures += not check(
                f"[{r.scenario_id}] c cost_indiv sums to cost_total (mode {cr.repart_mode})",
                np.isclose(cr.cost_indiv.sum(), cr.cost_total),
            )
            failures += not check(
                f"[{r.scenario_id}] c truck counts >= -1e-9 (mode {cr.repart_mode})",
                np.all(cr.n_trucks_i >= -1e-9),
            )
            failures += not check(
                f"[{r.scenario_id}] c total trucks finite (mode {cr.repart_mode})",
                np.isfinite(cr.tot_n_trucks),
            )

        if len(r.c_list) == 2:
            failures += not check(
                f"[{r.scenario_id}] collaborative total cost is mode-invariant",
                np.isclose(c_by_mode(r, 1).cost_total, c_by_mode(r, 2).cost_total),
            )

    return failures


def check_batch_sanity(records):
    print("\n-- Batch-level sanity --")
    failures = 0

    rate = failure_rate(records)
    failures += not check(f"failure_rate ({rate:.4f}) < 0.05", rate < 0.05)

    summary_df = to_summary_df(records)
    failures += not check(
        "to_summary_df has one row per record",
        len(summary_df) == len(records),
    )

    long_df = to_long_df(records)
    expected_long_rows = sum(r.params.k for r in records)
    failures += not check(
        "to_long_df has one row per (scenario, company)",
        len(long_df) == expected_long_rows,
    )

    return failures


def main():
    total_failures = 0

    fixture_failures, fixture_record = check_fixture()
    total_failures += fixture_failures
    total_failures += check_invariants([fixture_record], "fixture")

    batch = run_batch(200, seed=42)
    total_failures += check_invariants(batch, "run_batch(200, seed=42)")

    large_batch = run_batch(2000, seed=7)
    total_failures += check_batch_sanity(large_batch)

    print(f"\n{'=' * 40}")
    if total_failures == 0:
        print("ALL CHECKS PASSED")
        return 0
    else:
        print(f"{total_failures} CHECK(S) FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
