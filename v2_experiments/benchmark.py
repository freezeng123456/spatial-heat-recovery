"""
Single-threaded, reproducible benchmark for 05_spatial-heat-recovery (v2).

Methodology:
  - Locks BLAS/OpenMP to 1 thread before importing NumPy/SciPy.
  - Uses exact tridiagonal eigendecomposition (`scipy.linalg.eigh_tridiagonal`)
    as ground truth for all forward and inverse heat-response errors.
  - Reports median wall-clock time over 10 runs after 2 warm-up runs.
  - Separately reports contour time, QP time, total end-to-end time, and honest
    end-to-end speedup across:
      * parabolic_79 + Banded QP
      * talbot_12 + Banded QP
      * talbot_16 + Banded QP
      * unprojected `one` baseline
"""
import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import json
import math
import statistics
import time
import numpy as np
from scipy.optimize import minimize

from improved_algo import (
    MIN_A,
    MAX_A,
    T_DEFAULT,
    build_1d_tridiag,
    solve_1d_shifted,
    local_heat_exact_eigh,
    local_heat_parabolic_79,
    local_heat_talbot_fewpole,
    recover_conductivity_one,
    recover_conductivity_qp_banded,
    make_noise_vector,
    make_conductivity_field,
)


def time_median_ms(fn, n_warmup=2, n_repeats=10):
    """Run warm-ups then return (median_ms, last_result)."""
    res = None
    for _ in range(n_warmup):
        res = fn()
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times)), res


def _raw_talbot_unrestricted(a, u, n_poles, T=T_DEFAULT):
    """Diagnostic-only unrestricted Talbot evaluation to document N=32 cancellation."""
    M = build_1d_tridiag(a, T=T)
    N = int(n_poles)
    half = N // 2
    theta = (np.arange(half) + 0.5) * (math.pi / half)
    cot_term = 1.0 / np.tan(0.6407 * theta)
    z = N * (-0.6122 + 0.5017 * theta * cot_term + 0.2645j * theta)
    dz = N * (
        0.5017 * cot_term
        - 0.5017 * 0.6407 * theta * (1.0 + cot_term ** 2)
        + 0.2645j
    )
    dtheta = math.pi / half
    total = 0.0
    for zk, dzk in zip(z, dz):
        sol = solve_1d_shifted(M, u, zk)
        val = np.exp(zk) * np.dot(u, sol) * dzk
        total += float(np.imag(val)) * (dtheta / math.pi)
    return total


def verify_qp_against_slsqp(n=64, T=T_DEFAULT, delta=3e-6):
    """Independent optimality cross-check on n=64 against scipy SLSQP."""
    u = np.zeros(n, dtype=np.float64)
    u[: n // 4] = 1.0 / math.sqrt(n // 4)
    a_true = make_conductivity_field(n, "smooth")
    M_true = build_1d_tridiag(a_true, T=T)
    x_clean = solve_1d_shifted(M_true, u, 1.0)
    v = make_noise_vector(n, "checkerboard", np.random.default_rng(2026))
    x_noisy = x_clean + 0.8 * delta * v

    _, x_ipm, diag = recover_conductivity_qp_banded(u, x_noisy, T=T)

    # Independent formulation in x-space via SLSQP
    scale = T * n * n
    alpha_min = 1.0 / (scale * MAX_A)
    alpha_max = 1.0 / (scale * MIN_A)

    def obj(x):
        diff = x - x_noisy
        return 0.5 * float(np.dot(diff, diff))

    def jac(x):
        return x - x_noisy

    def eq_mass(x):
        return float(np.sum(x) - np.sum(u))

    def ineq_upper(x):
        # dx - alpha_min * F >= 0
        F = np.cumsum(u - x)[:-1]
        dx = x[:-1] - x[1:]
        return dx - alpha_min * F

    def ineq_lower(x):
        # alpha_max * F - dx >= 0
        F = np.cumsum(u - x)[:-1]
        dx = x[:-1] - x[1:]
        return alpha_max * F - dx

    res = minimize(
        obj,
        x_noisy.copy(),
        jac=jac,
        method="SLSQP",
        constraints=[
            {"type": "eq", "fun": eq_mass},
            {"type": "ineq", "fun": ineq_upper},
            {"type": "ineq", "fun": ineq_lower},
        ],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    return {
        "n_cells": n,
        "ipm_obj": float(f"{diag['obj_val']:.12e}"),
        "slsqp_obj": float(f"{res.fun:.12e}"),
        "rel_obj_diff": float(
            f"{abs(diag['obj_val'] - res.fun) / max(abs(res.fun), 1e-30):.3e}"
        ),
        "max_x_diff": float(f"{np.max(np.abs(x_ipm - res.x)):.3e}"),
        "ipm_kkt_passed": diag["kkt_passed"],
        "slsqp_success": bool(res.success),
    }


def verify_input_guards():
    """Confirm odd n_poles and n_poles > 20 are strictly rejected."""
    u = np.ones(16) / 4.0
    a = np.ones(15)
    checks = {}
    for bad_n in [3, 13, 22, 32]:
        try:
            local_heat_talbot_fewpole(a, u, n_poles=bad_n)
            checks[f"reject_n_{bad_n}"] = False
        except ValueError:
            checks[f"reject_n_{bad_n}"] = True
    return checks


def run_benchmarks():
    rng = np.random.default_rng(2026)
    delta = 3e-6
    results = {
        "config": {
            "threads": 1,
            "n_warmup": 2,
            "n_repeats": 10,
            "delta": delta,
            "a_bounds": [MIN_A, MAX_A],
            "reference_method": "scipy.linalg.eigh_tridiagonal",
        },
        "input_guards": verify_input_guards(),
        "qp_independent_check": verify_qp_against_slsqp(),
        "talbot32_postmortem": [],
        "contour_accuracy": [],
        "recovery_benchmark": [],
        "recovery_multi_T_check": [],
    }

    # 1. Forward contour accuracy & speed across n in {512, 2048}, T in {1e-3, 0.08, 1.0}, smooth & step
    for n in [512, 2048]:
        u = np.zeros(n, dtype=np.float64)
        u[: n // 4] = 1.0 / math.sqrt(n // 4)
        for field_type in ["smooth", "step"]:
            a_true = make_conductivity_field(n, field_type)
            for T in [1e-3, 0.08, 1.0]:
                h_exact = local_heat_exact_eigh(a_true, u, T=T)

                t_79, (h_79, s_79) = time_median_ms(
                    lambda: local_heat_parabolic_79(a_true, u, T=T)
                )
                row_base = {
                    "n_cells": n,
                    "field": field_type,
                    "T": T,
                    "h_exact": float(f"{h_exact:.15f}"),
                    "parabolic_79": {
                        "solves": s_79,
                        "abs_err": float(f"{abs(h_79 - h_exact):.3e}"),
                        "time_ms": round(t_79, 4),
                    },
                }
                for npoles in [12, 16, 20]:
                    t_t, (h_t, s_t) = time_median_ms(
                        lambda npoles=npoles: local_heat_talbot_fewpole(
                            a_true, u, n_poles=npoles, T=T
                        )
                    )
                    row_base[f"talbot_{npoles}"] = {
                        "solves": s_t,
                        "abs_err": float(f"{abs(h_t - h_exact):.3e}"),
                        "time_ms": round(t_t, 4),
                        "contour_speedup_vs_79": round(t_79 / max(t_t, 1e-9), 2),
                    }
                results["contour_accuracy"].append(row_base)

                # Document v1 talbot_32 cancellation bug at n=2048, T=0.08
                if n == 2048 and T == 0.08:
                    h_32 = _raw_talbot_unrestricted(a_true, u, 32, T=T)
                    results["talbot32_postmortem"].append({
                        "n_cells": n,
                        "field": field_type,
                        "T": T,
                        "parabolic_79_true_err": float(f"{abs(h_79 - h_exact):.3e}"),
                        "talbot_32_true_err": float(f"{abs(h_32 - h_exact):.3e}"),
                        "talbot_16_true_err": row_base["talbot_16"]["abs_err"],
                    })

    # 2. End-to-end noisy spatial heat recovery (n in {512, 2048}, smooth & step, 3 noise modes, T=0.08)
    for n in [512, 2048]:
        u = np.zeros(n, dtype=np.float64)
        u[: n // 4] = 1.0 / math.sqrt(n // 4)
        for field_type in ["smooth", "step"]:
            a_true = make_conductivity_field(n, field_type)
            h_exact = local_heat_exact_eigh(a_true, u, T=T_DEFAULT)
            M_true = build_1d_tridiag(a_true, T=T_DEFAULT)
            x_clean = solve_1d_shifted(M_true, u, 1.0)

            for noise_mode in ["checkerboard", "gaussian", "lowfreq"]:
                v = make_noise_vector(n, noise_mode, rng)
                x_noisy = x_clean + 0.8 * delta * v

                # Banded Primal-Dual QP recovery
                t_qp, (a_qp, _, qp_diag) = time_median_ms(
                    lambda: recover_conductivity_qp_banded(u, x_noisy, T=T_DEFAULT)
                )
                # Unprojected baseline `one`
                t_one, (a_one, _) = time_median_ms(
                    lambda: recover_conductivity_one(u, x_noisy, T=T_DEFAULT)
                )

                # Contour evaluations on QP-recovered conductivity
                t_c79, (h_qp_79, _) = time_median_ms(
                    lambda: local_heat_parabolic_79(a_qp, u, T=T_DEFAULT)
                )
                t_c12, (h_qp_12, _) = time_median_ms(
                    lambda: local_heat_talbot_fewpole(a_qp, u, n_poles=12, T=T_DEFAULT)
                )
                t_c16, (h_qp_16, _) = time_median_ms(
                    lambda: local_heat_talbot_fewpole(a_qp, u, n_poles=16, T=T_DEFAULT)
                )

                # Contour evaluations on unprojected `one` baseline
                t_one_c79, (h_one_79, _) = time_median_ms(
                    lambda: local_heat_parabolic_79(a_one, u, T=T_DEFAULT)
                )
                t_one_c16, (h_one_16, _) = time_median_ms(
                    lambda: local_heat_talbot_fewpole(a_one, u, n_poles=16, T=T_DEFAULT)
                )

                tot_79 = t_qp + t_c79
                tot_12 = t_qp + t_c12
                tot_16 = t_qp + t_c16

                err_qp_79 = abs(h_qp_79 - h_exact)
                err_qp_12 = abs(h_qp_12 - h_exact)
                err_qp_16 = abs(h_qp_16 - h_exact)
                err_one_79 = abs(h_one_79 - h_exact)
                err_one_16 = abs(h_one_16 - h_exact)

                results["recovery_benchmark"].append({
                    "n_cells": n,
                    "field": field_type,
                    "T": T_DEFAULT,
                    "noise_mode": noise_mode,
                    "qp_status": qp_diag["status"],
                    "qp_kkt_passed": qp_diag["kkt_passed"],
                    "qp_iters": qp_diag["iters"],
                    "qp_primal_res": float(f"{qp_diag['primal_res']:.2e}"),
                    "qp_primal_viol": float(f"{qp_diag['primal_viol']:.2e}"),
                    "qp_dual_res": float(f"{qp_diag['dual_res']:.2e}"),
                    "qp_duality_gap": float(f"{qp_diag['duality_gap']:.2e}"),
                    "qp_time_ms": round(t_qp, 3),
                    "one_time_ms": round(t_one, 4),
                    "contour_ms_79": round(t_c79, 3),
                    "contour_ms_talbot12": round(t_c12, 3),
                    "contour_ms_talbot16": round(t_c16, 3),
                    "total_ms_qp_79": round(tot_79, 3),
                    "total_ms_qp_talbot12": round(tot_12, 3),
                    "total_ms_qp_talbot16": round(tot_16, 3),
                    "total_ms_one_79": round(t_one + t_one_c79, 3),
                    "total_ms_one_talbot16": round(t_one + t_one_c16, 3),
                    "e2e_speedup_talbot12_vs_79": round(tot_79 / max(tot_12, 1e-9), 2),
                    "e2e_speedup_talbot16_vs_79": round(tot_79 / max(tot_16, 1e-9), 2),
                    "err_qp_79": float(f"{err_qp_79:.3e}"),
                    "err_qp_talbot12": float(f"{err_qp_12:.3e}"),
                    "err_qp_talbot16": float(f"{err_qp_16:.3e}"),
                    "err_one_79": float(f"{err_one_79:.3e}"),
                    "err_one_talbot16": float(f"{err_one_16:.3e}"),
                    "accuracy_gain_qp16_vs_one": round(
                        err_one_16 / max(err_qp_16, 1e-18), 2
                    ),
                })

    # 3. Additional multi-T recovery verification (T in {1e-3, 1.0}, n=2048, checkerboard)
    n = 2048
    u = np.zeros(n, dtype=np.float64)
    u[: n // 4] = 1.0 / math.sqrt(n // 4)
    v_cb = make_noise_vector(n, "checkerboard", rng)
    for field_type in ["smooth", "step"]:
        a_true = make_conductivity_field(n, field_type)
        for T in [1e-3, 1.0]:
            h_exact = local_heat_exact_eigh(a_true, u, T=T)
            M_true = build_1d_tridiag(a_true, T=T)
            x_clean = solve_1d_shifted(M_true, u, 1.0)
            x_noisy = x_clean + 0.8 * delta * v_cb

            t_qp, (a_qp, _, qp_diag) = time_median_ms(
                lambda: recover_conductivity_qp_banded(u, x_noisy, T=T)
            )
            a_one, _ = recover_conductivity_one(u, x_noisy, T=T)
            h_qp_16, _ = local_heat_talbot_fewpole(a_qp, u, n_poles=16, T=T)
            h_one_16, _ = local_heat_talbot_fewpole(a_one, u, n_poles=16, T=T)
            results["recovery_multi_T_check"].append({
                "n_cells": n,
                "field": field_type,
                "T": T,
                "noise_mode": "checkerboard",
                "qp_status": qp_diag["status"],
                "qp_kkt_passed": qp_diag["kkt_passed"],
                "qp_iters": qp_diag["iters"],
                "qp_time_ms": round(t_qp, 3),
                "err_qp_talbot16": float(f"{abs(h_qp_16 - h_exact):.3e}"),
                "err_one_talbot16": float(f"{abs(h_one_16 - h_exact):.3e}"),
            })

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("05_spatial-heat-recovery v2 benchmark complete.")
    print("Input guards:", results["input_guards"])
    print("SLSQP independent check:", results["qp_independent_check"])
    print("Talbot-32 postmortem:", results["talbot32_postmortem"])
    print(f"Contour cases: {len(results['contour_accuracy'])}, Recovery cases: {len(results['recovery_benchmark'])}")


if __name__ == "__main__":
    run_benchmarks()
