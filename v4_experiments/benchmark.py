"""
v4.1 Red-Team Counterexample Tests & v3 Comparison Benchmarks
for Project 05: spatial-heat-recovery.

Run with single-threaded BLAS:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Tuple

import numpy as np
from scipy import linalg

from improved_algo import (
    HomogenizedSkeleton2D,
    MultiplicativeSkeleton2D,
    banded_to_dense,
    bregman_debias_1d_v4,
    build_tridiag_upper_banded,
    diagnose_aq_identifiability,
    fit_additive_anisotropic_v3,
    fit_multiplicative_isotropic_v4,
    huber_tv_value_and_grad,
    recover_2d_strong_form_v3,
    recover_2d_weak_galerkin_v4,
    soc_ipm_banded_woodbury,
    solve_1d_neumann_aq,
    solve_2d_additive_v3,
    solve_2d_pcg_with_skeleton,
    solve_2d_true_isotropic,
    solve_banded_woodbury_soc,
)


def rel_err(est: np.ndarray, true: np.ndarray) -> float:
    return float(linalg.norm(est - true) / linalg.norm(true))


# =============================================================================
# Red Team 1: Isotropic Scalar Field a(x,y) = 0.5 + x + y (+ non-separable eps)
# =============================================================================

def run_red_team_1() -> Dict[str, Any]:
    n = 64
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1.0 - h, n)
    y = np.linspace(h, 1.0 - h, n)
    X, Y = np.meshgrid(x, y)

    # Smooth multi-frequency source
    f = 2.0 * np.sin(np.pi * X) * np.sin(np.pi * Y) + 0.8 * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)

    # Primary Red-Team 1 counterexample: isotropic linear ramp a(x,y) = 0.5 + x + y
    a_ramp = 0.5 + X + Y
    u_true = solve_2d_true_isotropic(a_ramp, f)

    # Algebraic exactness check of MultiplicativeSkeleton2D on an exact multiplicative field
    ax_ex = 1.0 + 0.4 * np.sin(np.pi * x)
    ay_ex = 1.0 + 0.3 * np.cos(np.pi * y)
    a_ex = np.outer(ay_ex, ax_ex)
    u_ex_true = solve_2d_true_isotropic(a_ex, f)
    u_ex_mul = MultiplicativeSkeleton2D(ax_ex, ay_ex).solve(f)
    exact_mul_err = rel_err(u_ex_mul, u_ex_true)
    assert exact_mul_err < 1e-12, f"GEVP multiplicative solve must be exact on separable field, got {exact_mul_err}"

    # 1. Old v3 additive anisotropic skeleton diag(a_x(x), a_y(y))
    t0 = time.perf_counter()
    ax_add, ay_add = fit_additive_anisotropic_v3(a_ramp)
    u_add = solve_2d_additive_v3(ax_add, ay_add, f)
    t_add_ms = (time.perf_counter() - t0) * 1000.0
    err_u_add = rel_err(u_add, u_true)
    aniso_defect_add = float(
        linalg.norm(ax_add[None, :] - ay_add[:, None]) / linalg.norm(a_ramp)
    )

    # 2. v4.1 multiplicative isotropic skeleton a_x(x) * a_y(y) via GEVP
    t0 = time.perf_counter()
    ax_mul, ay_mul, a_mul = fit_multiplicative_isotropic_v4(a_ramp)
    skel_mul = MultiplicativeSkeleton2D(ax_mul, ay_mul)
    u_mul = skel_mul.solve(f)
    t_mul_ms = (time.perf_counter() - t0) * 1000.0
    err_u_mul = rel_err(u_mul, u_true)
    err_a_mul = rel_err(a_mul, a_ramp)

    # 3. v4.1 homogenized scalar skeleton a_bar * (-Delta_h) via 2D DST
    t0 = time.perf_counter()
    skel_hom = HomogenizedSkeleton2D(a_ramp, mode="geometric")
    u_hom = skel_hom.solve(f)
    t_hom_ms = (time.perf_counter() - t0) * 1000.0
    err_u_hom = rel_err(u_hom, u_true)

    # 4. Exact isotropic solve via PCG preconditioned by v4.1 skeletons
    u_pcg_mul, it_mul, t_pcg_mul_ms = solve_2d_pcg_with_skeleton(a_ramp, f, skeleton="multiplicative", rtol=1e-10)
    u_pcg_hom, it_hom, t_pcg_hom_ms = solve_2d_pcg_with_skeleton(a_ramp, f, skeleton="homogenized", rtol=1e-10)
    err_pcg_mul = rel_err(u_pcg_mul, u_true)
    err_pcg_hom = rel_err(u_pcg_hom, u_true)

    # 5. Non-separable perturbation ablation (eps = 0.2, 0.5) comparing against v3 (1.76e-3 / 3.73e-3)
    perturbation_results = {}
    for eps in (0.2, 0.5):
        a_eps = (1.0 + 0.3 * np.sin(np.pi * X)) * (1.0 + 0.3 * np.sin(np.pi * Y)) + eps * np.sin(np.pi * X * Y)
        u_eps_true = solve_2d_true_isotropic(a_eps, f)
        ax_e, ay_e, _ = fit_multiplicative_isotropic_v4(a_eps)
        u_eps_mul = MultiplicativeSkeleton2D(ax_e, ay_e).solve(f)
        u_eps_pcg, it_e, t_e_ms = solve_2d_pcg_with_skeleton(a_eps, f, skeleton="multiplicative", rtol=1e-10)
        perturbation_results[f"eps_{eps}"] = {
            "mul_skeleton_rel_u_err": rel_err(u_eps_mul, u_eps_true),
            "pcg_mul_rel_u_err": rel_err(u_eps_pcg, u_eps_true),
            "pcg_mul_iters": it_e,
            "pcg_mul_time_ms": t_e_ms,
        }

    # Assertions for Red Team 1
    assert err_u_mul < 0.4 * err_u_add, (
        f"Multiplicative skeleton should substantially beat v3 additive on 0.5+x+y: {err_u_mul} vs {err_u_add}"
    )
    assert err_a_mul < 0.05, f"Rank-1 multiplicative fit of 0.5+x+y should be <5%, got {err_a_mul}"
    assert err_pcg_mul < 1e-9 and err_pcg_hom < 1e-9, "PCG with v4.1 skeletons must reach <1e-9 exact isotropic accuracy"
    assert it_mul < it_hom, f"Multiplicative GEVP preconditioner should converge in fewer PCG iters than homogenized: {it_mul} vs {it_hom}"

    return {
        "grid": f"{n}x{n}",
        "field": "a(x,y) = 0.5 + x + y",
        "exact_separable_gevp_rel_err": exact_mul_err,
        "v3_additive_anisotropic": {
            "rel_u_err": err_u_add,
            "anisotropy_defect": aniso_defect_add,
            "time_ms": t_add_ms,
        },
        "v4_multiplicative_gevp": {
            "rel_u_err": err_u_mul,
            "rel_a_approx_err": err_a_mul,
            "anisotropy_defect": 0.0,
            "time_ms": t_mul_ms,
        },
        "v4_homogenized_dst": {
            "rel_u_err": err_u_hom,
            "anisotropy_defect": 0.0,
            "time_ms": t_hom_ms,
        },
        "v4_pcg_multiplicative": {
            "rel_u_err": err_pcg_mul,
            "iters": it_mul,
            "time_ms": t_pcg_mul_ms,
        },
        "v4_pcg_homogenized": {
            "rel_u_err": err_pcg_hom,
            "iters": it_hom,
            "time_ms": t_pcg_hom_ms,
        },
        "non_separable_perturbations": perturbation_results,
        "passed": True,
    }


# =============================================================================
# Red Team 2: 2D Noisy Data (SNR 20 dB) — Weak-Form Galerkin vs Strong-Form FD
# =============================================================================

def run_red_team_2() -> Dict[str, Any]:
    rng = np.random.default_rng(2026)
    n = 64
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1.0 - h, n)
    y = np.linspace(h, 1.0 - h, n)
    X, Y = np.meshgrid(x, y)

    a_true = 0.5 + X + Y
    f = (
        2.5 * np.sin(np.pi * X) * np.sin(np.pi * Y)
        + 1.2 * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)
        + 1.0 * np.sin(np.pi * X) * np.sin(2.0 * np.pi * Y)
    )
    u_true = solve_2d_true_isotropic(a_true, f)

    snr_db = 20.0
    rel_noise = 10.0 ** (-snr_db / 20.0)
    raw_noise = rng.standard_normal(u_true.shape)
    noise = raw_noise * (rel_noise * linalg.norm(u_true) / linalg.norm(raw_noise))
    u_obs = u_true + noise

    # Strong-form v3 baseline
    t0 = time.perf_counter()
    a_strong = recover_2d_strong_form_v3(u_obs, f, deg=2, reg_lambda=1e-4)
    t_strong_ms = (time.perf_counter() - t0) * 1000.0
    err_strong = rel_err(a_strong, a_true)

    # Weak-form Galerkin v4.1
    t0 = time.perf_counter()
    a_weak = recover_2d_weak_galerkin_v4(u_obs, f, deg=2, n_test_1d=5, reg_lambda=1e-5)
    t_weak_ms = (time.perf_counter() - t0) * 1000.0
    err_weak = rel_err(a_weak, a_true)

    # Smooth non-linear isotropic field at SNR 20 dB
    a_smooth = 1.2 + 0.4 * np.cos(np.pi * X) * np.cos(np.pi * Y) + 0.25 * np.cos(np.pi * X)
    u_sm_true = solve_2d_true_isotropic(a_smooth, f)
    raw_n2 = rng.standard_normal(u_sm_true.shape)
    u_sm_obs = u_sm_true + raw_n2 * (rel_noise * linalg.norm(u_sm_true) / linalg.norm(raw_n2))
    err_sm_strong = rel_err(recover_2d_strong_form_v3(u_sm_obs, f, deg=2, reg_lambda=1e-4), a_smooth)
    err_sm_weak = rel_err(recover_2d_weak_galerkin_v4(u_sm_obs, f, deg=2, n_test_1d=5, reg_lambda=1e-5), a_smooth)

    # Assertions for Red Team 2
    assert err_strong > 0.75, f"Expected strong-form EIV collapse at SNR 20 dB, got {err_strong}"
    assert err_weak < 0.10, f"Weak-form Galerkin must accurately recover a(x,y)=0.5+x+y at SNR 20 dB, got {err_weak}"
    assert err_sm_weak < 0.12 and err_sm_weak < 0.2 * err_sm_strong, (
        f"Weak-form Galerkin must beat strong-form on smooth field: {err_sm_weak} vs {err_sm_strong}"
    )

    return {
        "grid": f"{n}x{n}",
        "snr_db": snr_db,
        "relative_noise_level": rel_noise,
        "linear_ramp_field": {
            "v3_strong_form_rel_a": err_strong,
            "v3_strong_form_mean_a": float(np.mean(a_strong)),
            "true_mean_a": float(np.mean(a_true)),
            "v3_strong_form_time_ms": t_strong_ms,
            "v4_weak_galerkin_rel_a": err_weak,
            "v4_weak_galerkin_mean_a": float(np.mean(a_weak)),
            "v4_weak_galerkin_time_ms": t_weak_ms,
            "error_reduction_factor": float(err_strong / max(err_weak, 1e-12)),
        },
        "smooth_cosine_field": {
            "v3_strong_form_rel_a": err_sm_strong,
            "v4_weak_galerkin_rel_a": err_sm_weak,
            "error_reduction_factor": float(err_sm_strong / max(err_sm_weak, 1e-12)),
        },
        "passed": True,
    }


# =============================================================================
# Red Team 3: Single Eigenmode Source f = cos(pi x) Identifiability Diagnostic
# =============================================================================

def run_red_team_3() -> Dict[str, Any]:
    n = 128
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    a_true = 1.5
    q_true = 2.0

    # Unidentifiable single eigenmode source f = cos(pi x)
    f_single = np.cos(np.pi * x)
    u_single = solve_1d_neumann_aq(a_true, q_true, f_single, x)
    diag_single = diagnose_aq_identifiability(u_single, x, n_modes_a=1, n_modes_q=1)

    # Multi-mode identifiable control source
    f_multi = np.cos(np.pi * x) + 0.8 * np.cos(2.0 * np.pi * x) + 0.5 * np.cos(3.0 * np.pi * x)
    u_multi = solve_1d_neumann_aq(a_true, q_true, f_multi, x)
    diag_multi = diagnose_aq_identifiability(u_multi, x, n_modes_a=1, n_modes_q=1)

    # Multi-mode parameter basis check on single eigenmode
    diag_single_multi_param = diagnose_aq_identifiability(u_single, x, n_modes_a=2, n_modes_q=2)

    lam1_disc = (2.0 / h) ** 2 * math.sin(0.5 * math.pi * h) ** 2

    # Assertions for Red Team 3
    assert diag_single["identifiable"] is False and diag_single["status"] == "ALARM_UNIDENTIFIABLE"
    assert diag_single["cond_num"] > 1e10 and diag_single["theta_min_deg"] < 1e-4
    assert abs(diag_single["null_ratio_dq_da"] + lam1_disc) / lam1_disc < 1e-6, (
        f"Expected nullspace trade-off ratio -{lam1_disc:.6f}, got {diag_single['null_ratio_dq_da']:.6f}"
    )
    assert diag_single_multi_param["identifiable"] is False
    assert diag_multi["identifiable"] is True and diag_multi["status"] == "IDENTIFIABLE"
    assert diag_multi["cond_num"] < 20.0 and diag_multi["theta_min_deg"] > 20.0

    return {
        "n": n,
        "true_params": {"a": a_true, "q": q_true},
        "expected_discrete_minus_lambda1": -lam1_disc,
        "single_eigenmode_f_cos_pi_x": diag_single,
        "single_eigenmode_multi_param": diag_single_multi_param,
        "multi_mode_control": diag_multi,
        "passed": True,
    }


# =============================================================================
# Red Team 4: 1D Bregman Debiasing (SNR 20/40/60 dB) + Banded Woodbury SOC-IPM
# =============================================================================

def _build_1d_heat_weak_operator(n: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 1D weak-form equation-error operator A in R^{n x n} for recovering
    piecewise-constant thermal conductivity a(x) hitting the box lower bound 0.5.
    """
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h

    a_true = np.ones(n, dtype=np.float64)
    a_true[x < 0.30] = 0.5
    a_true[(x >= 0.45) & (x <= 0.72)] = 1.8

    sigma_k = 0.02
    diff = x[:, None] - x[None, :]
    K = np.exp(-0.5 * (diff / sigma_k) ** 2)
    K = K / np.sum(K, axis=1, keepdims=True)
    flux_weight = 1.0 + 0.3 * np.cos(np.pi * x)
    A = K * flux_weight[None, :]
    return x, a_true, A


def run_red_team_4a_bregman() -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    n = 128
    _, a_true, A = _build_1d_heat_weak_operator(n=n)
    b_clean = A @ a_true

    snr_results = {}
    for snr_db in (20, 40, 60):
        rel_noise = 10.0 ** (-snr_db / 20.0)
        raw = rng.standard_normal(n)
        noise = raw * (rel_noise * linalg.norm(b_clean) / linalg.norm(raw))
        b_obs = b_clean + noise
        delta = float(linalg.norm(noise))

        t0 = time.perf_counter()
        res = bregman_debias_1d_v4(
            A, b_obs, noise_level=delta, a_min=0.5, a_max=3.0, tau=1.15, mu=1e-2, lam2_factor=1.0
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        rel_a_s1 = rel_err(res.x1, a_true)
        rel_a_s2 = rel_err(res.x2, a_true)

        # Verify that omitting nu^(1) breaks global Bregman non-negativity along nu^(1),
        # while subtracting nu^(1) keeps D_J^{p1}(x, x1) >= 0 everywhere.
        j1_val, grad_j1 = huber_tv_value_and_grad(res.x1, mu=1e-2)
        subgrad_err = float(linalg.norm(res.p1 - grad_j1))
        eps_probe = 1e-3 / max(float(linalg.norm(res.nu1)), 1e-12)
        x_probe = res.x1 + eps_probe * res.nu1
        jp_val, _ = huber_tv_value_and_grad(x_probe, mu=1e-2)
        p1_naive = res.p1 + res.nu1 / res.lam1
        d_probe_corrected = float(jp_val - j1_val - np.dot(res.p1, x_probe - res.x1))
        d_probe_naive = float(jp_val - j1_val - np.dot(p1_naive, x_probe - res.x1))

        # Assertions for Red Team 4a
        assert res.step_diff_norm > 1e-3, f"Bregman debiasing degenerated (x2 == x1) at SNR {snr_db}"
        assert res.bregman_dist >= -1e-12, f"Bregman distance must be non-negative, got {res.bregman_dist}"
        assert d_probe_corrected >= -1e-12 and d_probe_naive < 0.0, (
            f"Probe must show corrected D_J >= 0 ({d_probe_corrected}) and naive D_J < 0 ({d_probe_naive})"
        )
        assert subgrad_err < 1e-12, f"Subgradient identity p1 == grad J(x1) violated: {subgrad_err}"
        assert res.active_count > 0, f"Expected active box constraints at SNR {snr_db}"
        assert res.kkt_violation < 1e-6, f"Normal-cone KKT violation too large: {res.kkt_violation}"
        assert rel_a_s2 < rel_a_s1, (
            f"Bregman debiasing should improve rel_a at SNR {snr_db}: s1={rel_a_s1:.4f}, s2={rel_a_s2:.4f}"
        )

        snr_results[f"snr_{snr_db}db"] = {
            "snr_db": snr_db,
            "lam1": res.lam1,
            "illinois_iters": res.illinois_iters,
            "active_box_count": res.active_count,
            "nu1_norm": float(linalg.norm(res.nu1)),
            "kkt_violation": res.kkt_violation,
            "step_diff_norm_x2_minus_x1": res.step_diff_norm,
            "bregman_dist_x2": res.bregman_dist,
            "bregman_probe_corrected": d_probe_corrected,
            "bregman_probe_naive_no_nu": d_probe_naive,
            "rel_a_stage1_morozov": rel_a_s1,
            "rel_a_stage2_bregman": rel_a_s2,
            "rel_a_improvement_pct": float(100.0 * (rel_a_s1 - rel_a_s2) / rel_a_s1),
            "time_ms": elapsed_ms,
        }

    return {"n": n, "snr_sweep": snr_results, "passed": True}


def run_red_team_4b_woodbury_soc() -> Dict[str, Any]:
    rng = np.random.default_rng(7)

    # 1. Exactness & O(n) scaling of Banded + Rank-K Woodbury solver vs Dense solve
    K = 4
    scaling_rows = []
    for n in (256, 512, 1024, 2048, 4096):
        diag = np.full(n, 2.5, dtype=np.float64) + rng.uniform(0.1, 1.0, size=n)
        off = np.full(n - 1, -0.8, dtype=np.float64)
        B_ub = build_tridiag_upper_banded(diag, off)
        U = rng.standard_normal((n, K)) / math.sqrt(n)
        C_diag = rng.uniform(0.5, 5.0, size=K)
        rhs = rng.standard_normal(n)

        _ = solve_banded_woodbury_soc(B_ub, U, C_diag, rhs)
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            x_wood = solve_banded_woodbury_soc(B_ub, U, C_diag, rhs)
        t_wood_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        row: Dict[str, Any] = {
            "n": n,
            "K": K,
            "woodbury_time_ms": t_wood_ms,
        }

        if n <= 1024:
            M_dense = banded_to_dense(B_ub) + (U * C_diag[None, :]) @ U.T
            t0 = time.perf_counter()
            x_dense = linalg.solve(M_dense, rhs, assume_a="pos")
            t_dense_ms = (time.perf_counter() - t0) * 1000.0
            err_vs_dense = rel_err(x_wood, x_dense)
            assert err_vs_dense < 1e-12, f"Woodbury error vs dense exceeded 1e-12 at n={n}: {err_vs_dense}"
            row["dense_time_ms"] = t_dense_ms
            row["rel_err_vs_dense"] = err_vs_dense
            row["speedup_vs_dense"] = float(t_dense_ms / max(t_wood_ms, 1e-9))

        scaling_rows.append(row)

    t_512 = next(r["woodbury_time_ms"] for r in scaling_rows if r["n"] == 512)
    t_4096 = next(r["woodbury_time_ms"] for r in scaling_rows if r["n"] == 4096)
    scaling_ratio_8x = float(t_4096 / max(t_512, 1e-9))
    assert scaling_ratio_8x < 20.0, f"Woodbury solver scaling worse than O(n): 8x size gave {scaling_ratio_8x:.2f}x time"

    # 2. Full SOC-IPM driver with K=3 Morozov SOC constraints
    ipm_rows = []
    for n in (512, 1024, 2048):
        x_grid = np.linspace(0.0, 1.0, n)
        x_true = 1.0 + 0.5 * np.sin(2.0 * np.pi * x_grid)
        alpha_reg = 0.05
        H_diag = np.full(n, 2.0 * alpha_reg + 1e-3, dtype=np.float64)
        H_diag[0] = alpha_reg + 1e-3
        H_diag[-1] = alpha_reg + 1e-3
        H_off = np.full(n - 1, -alpha_reg, dtype=np.float64)
        c_vec = np.zeros(n, dtype=np.float64)

        A_blocks, b_blocks, taus = [], [], []
        for k in range(3):
            a_k = 1.0 + 0.2 * np.cos((k + 1) * np.pi * x_grid)
            noise_k = rng.standard_normal(n) * 0.02
            b_k = a_k * x_true + noise_k
            tau_k = 1.15 * float(linalg.norm(noise_k))
            A_blocks.append(a_k)
            b_blocks.append(b_k)
            taus.append(tau_k)

        ipm_out = soc_ipm_banded_woodbury(
            H_diag, H_off, c_vec, A_blocks, b_blocks, taus, tol=1e-10, max_iter=40
        )
        assert ipm_out["converged"] and ipm_out["kkt_res"] < 1e-10, (
            f"SOC-IPM failed to converge at n={n}: kkt={ipm_out['kkt_res']}"
        )
        ipm_rows.append({
            "n": n,
            "K_soc": 3,
            "iters": ipm_out["iters"],
            "kkt_res": ipm_out["kkt_res"],
            "time_ms": ipm_out["elapsed_ms"],
            "rel_x_err": rel_err(ipm_out["x"], x_true),
        })

    return {
        "woodbury_linear_solver": scaling_rows,
        "scaling_ratio_n512_to_n4096": scaling_ratio_8x,
        "full_soc_ipm_driver": ipm_rows,
        "passed": True,
    }


def main() -> None:
    t_total_start = time.perf_counter()

    blas_env = {
        k: os.environ.get(k, "UNSET")
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }

    rt1 = run_red_team_1()
    rt2 = run_red_team_2()
    rt3 = run_red_team_3()
    rt4a = run_red_team_4a_bregman()
    rt4b = run_red_team_4b_woodbury_soc()

    total_time_s = time.perf_counter() - t_total_start
    assert total_time_s < 60.0, f"Total runtime {total_time_s:.2f}s exceeded 60s budget!"

    results = {
        "version": "v4.1",
        "blas_env": blas_env,
        "total_runtime_s": round(total_time_s, 3),
        "red_team_1_2d_skeleton": rt1,
        "red_team_2_2d_weak_galerkin_snr20": rt2,
        "red_team_3_aq_identifiability": rt3,
        "red_team_4a_1d_bregman_debias": rt4a,
        "red_team_4b_woodbury_soc_ipm": rt4b,
        "all_passed": all([rt1["passed"], rt2["passed"], rt3["passed"], rt4a["passed"], rt4b["passed"]]),
    }

    with open("results.json", "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)

    print(f"ALL RED-TEAM TESTS PASSED in {total_time_s:.2f}s")
    print(f"  RT1 (2D 0.5+x+y): v3_add={rt1['v3_additive_anisotropic']['rel_u_err']:.3e} vs "
          f"v4_mul={rt1['v4_multiplicative_gevp']['rel_u_err']:.3e}, "
          f"PCG(mul)={rt1['v4_pcg_multiplicative']['iters']} iters ({rt1['v4_pcg_multiplicative']['time_ms']:.2f} ms)")
    print(f"  RT2 (2D SNR 20dB): strong={rt2['linear_ramp_field']['v3_strong_form_rel_a']:.4f} vs "
          f"weak_galerkin={rt2['linear_ramp_field']['v4_weak_galerkin_rel_a']:.4f}")
    print(f"  RT3 (f=cos(pi x)): status={rt3['single_eigenmode_f_cos_pi_x']['status']}, "
          f"cond={rt3['single_eigenmode_f_cos_pi_x']['cond_num']:.2e}, "
          f"ratio={rt3['single_eigenmode_f_cos_pi_x']['null_ratio_dq_da']:.6f} "
          f"(control: {rt3['multi_mode_control']['status']})")
    for k, v in rt4a["snr_sweep"].items():
        print(f"  RT4a ({k}): s1={v['rel_a_stage1_morozov']:.4f} -> s2={v['rel_a_stage2_bregman']:.4f} "
              f"(D_J={v['bregman_dist_x2']:.3e}, probe_corr={v['bregman_probe_corrected']:.3e}, "
              f"probe_naive={v['bregman_probe_naive_no_nu']:.3e}, active={v['active_box_count']}, ill={v['illinois_iters']})")
    max_wood_err = max(r["rel_err_vs_dense"] for r in rt4b["woodbury_linear_solver"] if "rel_err_vs_dense" in r)
    print(f"  RT4b (Woodbury SOC): max_err_vs_dense={max_wood_err:.2e}, "
          f"8x_scaling_ratio={rt4b['scaling_ratio_n512_to_n4096']:.2f}x, "
          f"IPM_kkt_2048={rt4b['full_soc_ipm_driver'][-1]['kkt_res']:.2e}")


if __name__ == "__main__":
    main()
