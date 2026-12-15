"""
Single-threaded, reproducible benchmark for 05_spatial-heat-recovery (v3).

Benchmarks all three v3 objectives under strict OPENBLAS_NUM_THREADS=1:
  1. 1D Accelerated Banded Mehrotra IPM v3 vs v2 across n in {512, 1024, 2048,
     4096, 8192}, verifying KKT residuals < 1e-11, end-to-end speedup with
     `talbot_16`, and empirical O(n) scaling slope.
  2. Noise-Robust Recovery under Gaussian noise (SNR in {20, 40, 60} dB):
     Unconstrained LS vs Tikhonov (Morozov) vs Monotone Flux Cone (Morozov H^1)
     vs Pure Monotone Flux Cone (lam=0), averaged across 5 random seeds.
  3. 2D Separable Spatial Heat Recovery Prototype on 32x32 and 64x64 grids:
     Forward & end-to-end comparison of 2D AD-IPM + Kronecker Talbot-16 vs
     2D Sparse LU baselines (Parabolic-79 & Talbot-16), plus an honest
     non-separable perturbation boundary test on 32x32.
  4. Regression checks: Talbot input guards & independent SLSQP cross-check.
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
import scipy.sparse as sp
import scipy.sparse.linalg as spla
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
    recover_conductivity_qp_banded_v3,
    recover_conductivity_tikhonov_morozov,
    recover_conductivity_qp_morozov,
    build_2d_general_sparse_M,
    solve_2d_resolvent_kronecker,
    local_heat_2d_exact,
    local_heat_2d_nonseparable_expm,
    local_heat_2d_kronecker_talbot,
    local_heat_2d_sparse_talbot,
    local_heat_2d_sparse_p79,
    recover_2d_separable_one,
    recover_2d_separable_ad_ipm,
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


def verify_v3_against_slsqp(n=64, T=T_DEFAULT, delta=3e-6):
    """Independent optimality cross-check of v3 Banded IPM against scipy SLSQP."""
    u = np.zeros(n, dtype=np.float64)
    u[: n // 4] = 1.0 / math.sqrt(n // 4)
    a_true = make_conductivity_field(n, "smooth")
    M_true = build_1d_tridiag(a_true, T=T)
    x_clean = solve_1d_shifted(M_true, u, 1.0)
    v = make_noise_vector(n, "checkerboard", np.random.default_rng(2026))
    x_noisy = x_clean + 0.8 * delta * v

    _, x_v3, diag = recover_conductivity_qp_banded_v3(u, x_noisy, T=T, kkt_tol=1e-11)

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
        F = np.cumsum(u - x)[:-1]
        dx = x[:-1] - x[1:]
        return dx - alpha_min * F

    def ineq_lower(x):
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
        "v3_obj": float(f"{diag['obj_val']:.12e}"),
        "slsqp_obj": float(f"{res.fun:.12e}"),
        "rel_obj_diff": float(
            f"{abs(diag['obj_val'] - res.fun) / max(abs(res.fun), 1e-30):.3e}"
        ),
        "max_x_diff": float(f"{np.max(np.abs(x_v3 - res.x)):.3e}"),
        "v3_kkt_passed": diag["kkt_passed"],
        "v3_iters": diag["iters"],
        "slsqp_success": bool(res.success),
    }


def benchmark_1d_scaling_and_v3_ipm():
    """Suite 1: 1D v3 vs v2 Banded IPM scaling across n in {512..8192}."""
    rng = np.random.default_rng(2026)
    delta = 3e-6
    ns = [512, 1024, 2048, 4096, 8192]
    rows = []

    for n in ns:
        u = np.zeros(n, dtype=np.float64)
        u[: n // 4] = 1.0 / math.sqrt(n // 4)
        n_rep = 10 if n <= 4096 else 7
        for field_type in ["smooth", "step"]:
            a_true = make_conductivity_field(n, field_type)
            M_true = build_1d_tridiag(a_true, T=T_DEFAULT)
            x_clean = solve_1d_shifted(M_true, u, 1.0)
            # Exact ground truth: eigh for n <= 2048, talbot_20 (1e-12) for n >= 4096
            if n <= 2048:
                h_ref = local_heat_exact_eigh(a_true, u, T=T_DEFAULT)
                ref_kind = "eigh_tridiagonal"
            else:
                h_ref, _ = local_heat_talbot_fewpole(a_true, u, n_poles=20, T=T_DEFAULT)
                ref_kind = "talbot_20"

            for noise_mode in ["checkerboard", "gaussian"]:
                v = make_noise_vector(n, noise_mode, rng)
                x_noisy = x_clean + 0.8 * delta * v

                t_v2, (a_v2, x_v2, d_v2) = time_median_ms(
                    lambda: recover_conductivity_qp_banded(u, x_noisy, T=T_DEFAULT),
                    n_warmup=2, n_repeats=n_rep,
                )
                t_v3, (a_v3, x_v3, d_v3) = time_median_ms(
                    lambda: recover_conductivity_qp_banded_v3(
                        u, x_noisy, T=T_DEFAULT, tol=1e-11, kkt_tol=1e-11, strict=True
                    ),
                    n_warmup=2, n_repeats=n_rep,
                )
                t_p79, (h_v2_p79, _) = time_median_ms(
                    lambda: local_heat_parabolic_79(a_v2, u, T=T_DEFAULT),
                    n_warmup=1, n_repeats=5,
                )
                t_t16, (h_v3_t16, _) = time_median_ms(
                    lambda: local_heat_talbot_fewpole(a_v3, u, n_poles=16, T=T_DEFAULT),
                    n_warmup=2, n_repeats=n_rep,
                )
                h_v2_t16, _ = local_heat_talbot_fewpole(a_v2, u, n_poles=16, T=T_DEFAULT)

                tot_v2_p79 = t_v2 + t_p79
                tot_v2_t16 = t_v2 + t_t16
                tot_v3_t16 = t_v3 + t_t16
                max_kkt_v3 = max(
                    d_v3["primal_res"],
                    d_v3["primal_viol"],
                    d_v3["dual_res"],
                    d_v3["duality_gap"],
                    d_v3["mass_res"],
                )

                rows.append({
                    "n_cells": n,
                    "field": field_type,
                    "noise_mode": noise_mode,
                    "ref_kind": ref_kind,
                    "v2_iters": d_v2["iters"],
                    "v3_iters": d_v3["iters"],
                    "v3_kkt_passed": d_v3["kkt_passed"],
                    "v3_max_kkt_res": float(f"{max_kkt_v3:.2e}"),
                    "v2_qp_ms": round(t_v2, 3),
                    "v3_qp_ms": round(t_v3, 3),
                    "qp_speedup_v3_vs_v2": round(t_v2 / max(t_v3, 1e-9), 2),
                    "p79_ms": round(t_p79, 3),
                    "t16_ms": round(t_t16, 3),
                    "tot_v2_p79_ms": round(tot_v2_p79, 3),
                    "tot_v2_t16_ms": round(tot_v2_t16, 3),
                    "tot_v3_t16_ms": round(tot_v3_t16, 3),
                    "e2e_speedup_v3t16_vs_v2t16": round(tot_v2_t16 / max(tot_v3_t16, 1e-9), 2),
                    "e2e_speedup_v3t16_vs_v2p79": round(tot_v2_p79 / max(tot_v3_t16, 1e-9), 2),
                    "err_v2_t16": float(f"{abs(h_v2_t16 - h_ref):.3e}"),
                    "err_v3_t16": float(f"{abs(h_v3_t16 - h_ref):.3e}"),
                    "max_x_diff_v3_vs_v2": float(f"{np.max(np.abs(x_v3 - x_v2)):.2e}"),
                })

    # Compute log-log O(n) scaling slopes across n in {1024, 2048, 4096, 8192}
    # (exclude n=512 Python dispatch overhead floor for cleaner asymptotic slope,
    #  and also report full 512..8192 slope for transparency)
    scaling_summary = {}
    for label, n_subset in [("n_512_to_8192", ns), ("n_2048_to_8192", [2048, 4096, 8192])]:
        log_n = np.log(np.array(n_subset, dtype=np.float64))
        v2_means = [
            float(np.mean([r["v2_qp_ms"] for r in rows if r["n_cells"] == n]))
            for n in n_subset
        ]
        v3_means = [
            float(np.mean([r["v3_qp_ms"] for r in rows if r["n_cells"] == n]))
            for n in n_subset
        ]
        e2e_v3_means = [
            float(np.mean([r["tot_v3_t16_ms"] for r in rows if r["n_cells"] == n]))
            for n in n_subset
        ]
        slope_v2 = float(np.polyfit(log_n, np.log(v2_means), 1)[0])
        slope_v3 = float(np.polyfit(log_n, np.log(v3_means), 1)[0])
        slope_e2e = float(np.polyfit(log_n, np.log(e2e_v3_means), 1)[0])
        scaling_summary[label] = {
            "v2_qp_slope": round(slope_v2, 3),
            "v3_qp_slope": round(slope_v3, 3),
            "v3_e2e_slope": round(slope_e2e, 3),
        }

    return rows, scaling_summary


def benchmark_noise_robust_morozov():
    """Suite 2: Gaussian noise SNR in {20, 40, 60} dB across 5 seeds."""
    n = 1024
    u = np.zeros(n, dtype=np.float64)
    u[: n // 4] = 1.0 / math.sqrt(n // 4)
    seeds = [2026, 2027, 2028, 2029, 2030]
    rows = []

    for field_type in ["smooth", "step"]:
        a_true = make_conductivity_field(n, field_type)
        M_true = build_1d_tridiag(a_true, T=T_DEFAULT)
        x_clean = solve_1d_shifted(M_true, u, 1.0)
        h_exact = local_heat_exact_eigh(a_true, u, T=T_DEFAULT)
        norm_x = float(np.linalg.norm(x_clean))
        norm_a = float(np.linalg.norm(a_true))

        for snr_db in [20, 40, 60]:
            delta_noise = norm_x * (10.0 ** (-snr_db / 20.0))
            metrics = {
                m: {"dh": [], "rel_x": [], "rel_a": [], "ms": [], "lam": [], "r0_ratio": [], "opt": [], "dual_res": [], "kkt_res": []}
                for m in ["unconstrained_ls", "tikhonov_morozov", "cone_morozov", "cone_pure"]
            }

            for sd in seeds:
                rng = np.random.default_rng(sd)
                eta = rng.standard_normal(n)
                eta *= delta_noise / float(np.linalg.norm(eta))
                x_noisy = x_clean + eta

                # 1. Unconstrained LS
                t0 = time.perf_counter()
                a_ls, d_ls = recover_conductivity_one(u, x_noisy, T=T_DEFAULT)
                ms_ls = (time.perf_counter() - t0) * 1000.0
                h_ls, _ = local_heat_talbot_fewpole(a_ls, u, 16, T=T_DEFAULT)
                metrics["unconstrained_ls"]["dh"].append(abs(h_ls - h_exact))
                metrics["unconstrained_ls"]["rel_x"].append(
                    float(np.linalg.norm(d_ls["x_proj"] - x_clean)) / norm_x
                )
                metrics["unconstrained_ls"]["rel_a"].append(
                    float(np.linalg.norm(a_ls - a_true)) / norm_a
                )
                metrics["unconstrained_ls"]["ms"].append(ms_ls)

                # 2. Tikhonov + Morozov (tau=1.02)
                t0 = time.perf_counter()
                a_tik, x_tik, d_tik = recover_conductivity_tikhonov_morozov(
                    u, x_noisy, delta_noise, T=T_DEFAULT, tau=1.02
                )
                ms_tik = (time.perf_counter() - t0) * 1000.0
                h_tik, _ = local_heat_talbot_fewpole(a_tik, u, 16, T=T_DEFAULT)
                metrics["tikhonov_morozov"]["dh"].append(abs(h_tik - h_exact))
                metrics["tikhonov_morozov"]["rel_x"].append(
                    float(np.linalg.norm(x_tik - x_clean)) / norm_x
                )
                metrics["tikhonov_morozov"]["rel_a"].append(
                    float(np.linalg.norm(a_tik - a_true)) / norm_a
                )
                metrics["tikhonov_morozov"]["ms"].append(ms_tik)
                metrics["tikhonov_morozov"]["lam"].append(d_tik["lam_star"])

                # 3. Monotone Flux Cone + Morozov H^1 (tau=1.00)
                t0 = time.perf_counter()
                a_cm, x_cm, d_cm = recover_conductivity_qp_morozov(
                    u, x_noisy, delta_noise, T=T_DEFAULT, tau=1.00, n_bisect=12
                )
                ms_cm = (time.perf_counter() - t0) * 1000.0
                h_cm, _ = local_heat_talbot_fewpole(a_cm, u, 16, T=T_DEFAULT)
                metrics["cone_morozov"]["dh"].append(abs(h_cm - h_exact))
                metrics["cone_morozov"]["rel_x"].append(
                    float(np.linalg.norm(x_cm - x_clean)) / norm_x
                )
                metrics["cone_morozov"]["rel_a"].append(
                    float(np.linalg.norm(a_cm - a_true)) / norm_a
                )
                metrics["cone_morozov"]["ms"].append(ms_cm)
                metrics["cone_morozov"]["lam"].append(d_cm["lam_star"])
                metrics["cone_morozov"]["r0_ratio"].append(d_cm["r0_over_delta"])
                metrics["cone_morozov"]["opt"].append(d_cm["status"] == "Optimal" and d_cm["kkt_passed"])
                metrics["cone_morozov"]["dual_res"].append(d_cm["dual_res"])
                metrics["cone_morozov"]["kkt_res"].append(
                    max(d_cm["primal_res"], d_cm["primal_viol"], d_cm["dual_res"], d_cm["duality_gap"], d_cm["mass_res"])
                )

                # 4. Pure Monotone Flux Cone (lam=0)
                t0 = time.perf_counter()
                a_c0, x_c0, d_c0 = recover_conductivity_qp_banded_v3(
                    u, x_noisy, T=T_DEFAULT, lam=0.0, strict=False
                )
                ms_c0 = (time.perf_counter() - t0) * 1000.0
                h_c0, _ = local_heat_talbot_fewpole(a_c0, u, 16, T=T_DEFAULT)
                metrics["cone_pure"]["dh"].append(abs(h_c0 - h_exact))
                metrics["cone_pure"]["rel_x"].append(
                    float(np.linalg.norm(x_c0 - x_clean)) / norm_x
                )
                metrics["cone_pure"]["rel_a"].append(
                    float(np.linalg.norm(a_c0 - a_true)) / norm_a
                )
                metrics["cone_pure"]["ms"].append(ms_c0)
                metrics["cone_pure"]["opt"].append(d_c0["status"] == "Optimal" and d_c0["kkt_passed"])
                metrics["cone_pure"]["dual_res"].append(d_c0["dual_res"])
                metrics["cone_pure"]["kkt_res"].append(
                    max(d_c0["primal_res"], d_c0["primal_viol"], d_c0["dual_res"], d_c0["duality_gap"], d_c0["mass_res"])
                )

            row = {
                "n_cells": n,
                "field": field_type,
                "snr_db": snr_db,
                "delta_noise": float(f"{delta_noise:.3e}"),
                "n_seeds": len(seeds),
            }
            for mname, md in metrics.items():
                entry = {
                    "median_dh": float(f"{statistics.median(md['dh']):.3e}"),
                    "mean_dh": float(f"{statistics.mean(md['dh']):.3e}"),
                    "median_rel_x": float(f"{statistics.median(md['rel_x']):.3e}"),
                    "median_rel_a": float(f"{statistics.median(md['rel_a']):.3e}"),
                    "median_ms": round(statistics.median(md["ms"]), 2),
                }
                if md["lam"]:
                    entry["median_lam"] = float(f"{statistics.median(md['lam']):.2e}")
                if md["r0_ratio"]:
                    entry["median_r0_over_delta"] = round(statistics.median(md["r0_ratio"]), 4)
                if md["opt"]:
                    entry["optimal_rate"] = f"{sum(md['opt'])}/{len(md['opt'])}"
                if md["dual_res"]:
                    entry["max_dual_res"] = float(f"{max(md['dual_res']):.2e}")
                if md["kkt_res"]:
                    entry["max_kkt_res"] = float(f"{max(md['kkt_res']):.2e}")
                row[mname] = entry
            rows.append(row)

    return rows


def benchmark_2d_separable_prototype():
    """Suite 3: 2D separable 32x32 & 64x64 + non-separable boundary check."""
    rng = np.random.default_rng(2026)
    forward_rows = []
    recovery_rows = []

    for nx in [32, 64]:
        ny = nx
        U = np.zeros((nx, ny), dtype=np.float64)
        U[: nx // 4, : ny // 4] = 1.0
        U /= float(np.linalg.norm(U))

        ax_true = make_conductivity_field(nx, "smooth")
        ay_true = make_conductivity_field(ny, "step")
        h_exact = local_heat_2d_exact(ax_true, ay_true, U, T=T_DEFAULT)

        # Forward contour benchmarks
        t_kt, (h_kt, s_kt) = time_median_ms(
            lambda: local_heat_2d_kronecker_talbot(ax_true, ay_true, U, 16, T=T_DEFAULT),
            n_warmup=2, n_repeats=10,
        )
        t_st, (h_st, s_st) = time_median_ms(
            lambda: local_heat_2d_sparse_talbot(ax_true, ay_true, U, 16, T=T_DEFAULT),
            n_warmup=1, n_repeats=5,
        )
        t_sp79, (h_sp79, s_sp79) = time_median_ms(
            lambda: local_heat_2d_sparse_p79(ax_true, ay_true, U, T=T_DEFAULT),
            n_warmup=1, n_repeats=3,
        )
        forward_rows.append({
            "grid": f"{nx}x{ny}",
            "N_cells": nx * ny,
            "h_exact": float(f"{h_exact:.12f}"),
            "sparse_p79_err": float(f"{abs(h_sp79 - h_exact):.3e}"),
            "sparse_p79_ms": round(t_sp79, 2),
            "sparse_t16_err": float(f"{abs(h_st - h_exact):.3e}"),
            "sparse_t16_ms": round(t_st, 2),
            "kronecker_t16_err": float(f"{abs(h_kt - h_exact):.3e}"),
            "kronecker_t16_ms": round(t_kt, 3),
            "speedup_kron_vs_sparse_t16": round(t_st / max(t_kt, 1e-9), 1),
            "speedup_kron_vs_sparse_p79": round(t_sp79 / max(t_kt, 1e-9), 1),
        })

        # End-to-end noisy 2D recovery (1. 2D Gaussian SNR=40dB, 2. 1D-aligned stripe noise)
        X_clean = solve_2d_resolvent_kronecker(ax_true, ay_true, U, T=T_DEFAULT)
        norm_X = float(np.linalg.norm(X_clean))

        noise_specs = []
        # Gaussian SNR=40dB
        eta_g = rng.standard_normal((nx, ny))
        eta_g *= (norm_X * 1e-2) / float(np.linalg.norm(eta_g))
        noise_specs.append(("gaussian_40dB", eta_g))

        # High-frequency stripe checkerboard that does NOT cancel under marginals
        ii = np.where(np.arange(nx) % 2 == 0, 1.0, -1.0)[:, None]
        jj = np.where(np.arange(ny) % 2 == 0, 1.0, -1.0)[None, :]
        eta_s = ii + jj
        eta_s *= (norm_X * 1e-3) / float(np.linalg.norm(eta_s))
        noise_specs.append(("stripe_hf_60dB", eta_s))

        for nlabel, eta in noise_specs:
            X_noisy = X_clean + eta

            t_one2d, (ax_one, ay_one, _) = time_median_ms(
                lambda: recover_2d_separable_one(U, X_noisy, T=T_DEFAULT),
                n_warmup=2, n_repeats=10,
            )
            t_ipm2d, (ax_ipm, ay_ipm, d_ipm) = time_median_ms(
                lambda: recover_2d_separable_ad_ipm(U, X_noisy, T=T_DEFAULT, strict=True),
                n_warmup=2, n_repeats=10,
            )

            h_one_kt, _ = local_heat_2d_kronecker_talbot(ax_one, ay_one, U, 16, T=T_DEFAULT)
            h_ipm_kt, _ = local_heat_2d_kronecker_talbot(ax_ipm, ay_ipm, U, 16, T=T_DEFAULT)

            # Reuse forward contour timings (same sparsity / size) for honest e2e totals
            tot_one_sp79 = t_one2d + t_sp79
            tot_ipm_st16 = t_ipm2d + t_st
            tot_ipm_kt16 = t_ipm2d + t_kt

            recovery_rows.append({
                "grid": f"{nx}x{ny}",
                "N_cells": nx * ny,
                "noise_mode": nlabel,
                "ipm_kkt_passed": d_ipm["kkt_passed"],
                "ipm_iters_xy": [d_ipm["iters_x"], d_ipm["iters_y"]],
                "ipm_max_kkt_res": float(f"{d_ipm['max_kkt_res']:.2e}"),
                "ipm_rec_ms": round(t_ipm2d, 3),
                "tot_unproj_sparse_p79_ms": round(tot_one_sp79, 2),
                "tot_ipm_sparse_t16_ms": round(tot_ipm_st16, 2),
                "tot_ipm_kron_t16_ms": round(tot_ipm_kt16, 3),
                "e2e_speedup_vs_sparse_p79": round(tot_one_sp79 / max(tot_ipm_kt16, 1e-9), 1),
                "e2e_speedup_vs_sparse_t16": round(tot_ipm_st16 / max(tot_ipm_kt16, 1e-9), 1),
                "err_unproj_2d": float(f"{abs(h_one_kt - h_exact):.3e}"),
                "err_ipm_kron_t16": float(f"{abs(h_ipm_kt - h_exact):.3e}"),
                "accuracy_gain_vs_unproj": round(
                    abs(h_one_kt - h_exact) / max(abs(h_ipm_kt - h_exact), 1e-18), 2
                ),
            })

    # Honest non-separable boundary test on 32x32:
    # A(x,y) = separable(ax, ay) + eps * sin(2*pi*x) * sin(2*pi*y)
    nx = ny = 32
    U = np.zeros((nx, ny), dtype=np.float64)
    U[: nx // 4, : ny // 4] = 1.0
    U /= float(np.linalg.norm(U))
    ax_base = make_conductivity_field(nx, "smooth")
    ay_base = make_conductivity_field(ny, "step")

    xf = np.linspace(0.0, 1.0, nx - 1)[:, None]
    yc = np.linspace(0.0, 1.0, ny)[None, :]
    xc = np.linspace(0.0, 1.0, nx)[:, None]
    yf = np.linspace(0.0, 1.0, ny - 1)[None, :]

    nonsep_rows = []
    for eps in [0.0, 0.2, 0.5]:
        Ax_2d = np.clip(ax_base[:, None] + eps * np.sin(2.0 * math.pi * xf) * np.sin(2.0 * math.pi * yc), MIN_A, MAX_A)
        Ay_2d = np.clip(ay_base[None, :] + eps * np.sin(2.0 * math.pi * xc) * np.sin(2.0 * math.pi * yf), MIN_A, MAX_A)
        M_gen = build_2d_general_sparse_M(Ax_2d, Ay_2d, T=T_DEFAULT)
        h_true_gen = local_heat_2d_nonseparable_expm(M_gen, U)
        I_gen = sp.eye(nx * ny, format="csc")
        x_gen_vec = spla.spsolve(I_gen + M_gen, U.ravel(order="F"))
        X_gen = x_gen_vec.reshape((nx, ny), order="F")

        # Apply separable 2D AD-IPM + Kronecker Talbot-16 (noiseless, isolating model mismatch)
        ax_rec, ay_rec, d_rec = recover_2d_separable_ad_ipm(U, X_gen, T=T_DEFAULT, strict=False)
        h_sep, _ = local_heat_2d_kronecker_talbot(ax_rec, ay_rec, U, 16, T=T_DEFAULT)
        nonsep_rows.append({
            "grid": "32x32",
            "nonsep_eps": eps,
            "h_exact_general": float(f"{h_true_gen:.12f}"),
            "h_separable_ipm_kron": float(f"{h_sep:.12f}"),
            "abs_model_mismatch_err": float(f"{abs(h_sep - h_true_gen):.3e}"),
            "kkt_passed": d_rec["kkt_passed"],
        })

    return forward_rows, recovery_rows, nonsep_rows


def run_benchmarks():
    t_start = time.perf_counter()
    results = {
        "version": "v3",
        "config": {
            "threads": 1,
            "T_default": T_DEFAULT,
            "a_bounds": [MIN_A, MAX_A],
            "kkt_tol_v3": 1e-11,
        },
        "input_guards": verify_input_guards(),
        "v3_slsqp_crosscheck": verify_v3_against_slsqp(),
    }

    print("[1/3] Running 1D v3 vs v2 scaling benchmark (n=512..8192)...")
    s1_rows, s1_scaling = benchmark_1d_scaling_and_v3_ipm()
    results["suite1_1d_scaling"] = s1_rows
    results["suite1_scaling_slopes"] = s1_scaling

    print("[2/3] Running 1D noise-robust Morozov benchmark (SNR=20,40,60 dB)...")
    s2_rows = benchmark_noise_robust_morozov()
    results["suite2_noise_robust_morozov"] = s2_rows

    print("[3/3] Running 2D separable Kronecker Talbot-IPM prototype (32x32, 64x64)...")
    s3_fwd, s3_rec, s3_nonsep = benchmark_2d_separable_prototype()
    results["suite3_2d_forward"] = s3_fwd
    results["suite3_2d_recovery"] = s3_rec
    results["suite3_2d_nonseparable_boundary"] = s3_nonsep

    results["total_benchmark_wall_s"] = round(time.perf_counter() - t_start, 2)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Done in {results['total_benchmark_wall_s']}s. Saved to {out_path}")
    print("Input guards:", results["input_guards"])
    print("SLSQP check:", results["v3_slsqp_crosscheck"])
    print("Scaling slopes:", results["suite1_scaling_slopes"])


if __name__ == "__main__":
    run_benchmarks()
