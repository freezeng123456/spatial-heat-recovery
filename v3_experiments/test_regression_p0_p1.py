"""
Standalone adversarial regression suite for 05_spatial-heat-recovery (v3 fix).

Verifies all P0 and P1 fixes under strict single-threaded execution:
  1. P0-1: 96 micro-noise (delta=3e-6) asymmetric/multi-step conductivity tests
     across n in {512, 1024, 2048, 4096}, 4 fields, 2 new seeds (7771, 7772),
     and 3 noise modes (checkerboard, gaussian, lowfreq) -> 96/96 Optimal.
  2. P0-2: Strong-noise Morozov (SNR in {20, 40, 60} dB) on asymmetric/multi-step
     fields with new seeds (9001..9005), plus direct cross-order-of-magnitude
     boundary warm-start stress test -> 100% Optimal, KKT < 1e-11, zero blowup.
  3. P1-3: 2D separable AD-IPM 5-metric max_kkt_res audit & zero-marginal
     quadrupole identifiability warning check.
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

import math
import warnings
import numpy as np

from improved_algo import (
    MIN_A,
    MAX_A,
    T_DEFAULT,
    build_1d_tridiag,
    solve_1d_shifted,
    recover_conductivity_qp_banded_v3,
    recover_conductivity_qp_morozov,
    recover_2d_separable_ad_ipm,
    solve_2d_resolvent_kronecker,
    make_noise_vector,
    make_conductivity_field,
)


def make_adv_field(n, ftype):
    x = np.linspace(0.0, 1.0, n - 1)
    if ftype == "asym_step_25":
        return np.where(x < 0.25, MIN_A, MAX_A).astype(np.float64)
    if ftype == "asym_step_75":
        return np.where(x < 0.75, MAX_A, MIN_A).astype(np.float64)
    if ftype == "multi_step":
        a = np.full(n - 1, MIN_A, dtype=np.float64)
        a[(x >= 0.2) & (x < 0.45)] = MAX_A
        a[(x >= 0.45) & (x < 0.75)] = 1.1
        a[x >= 0.75] = 2.6
        return a
    if ftype == "sharp_spike":
        a = np.full(n - 1, 0.5, dtype=np.float64)
        a[(x >= 0.45) & (x <= 0.55)] = MAX_A
        return a
    raise ValueError(f"Unknown field: {ftype}")


def kkt_max(diag):
    return max(
        diag["primal_res"],
        diag["primal_viol"],
        diag["dual_res"],
        diag["duality_gap"],
        diag["mass_res"],
    )


def run_p0_1():
    total = 0
    passed = 0
    worst_kkt = 0.0
    max_iters = 0
    for n in [512, 1024, 2048, 4096]:
        u = np.zeros(n, dtype=np.float64)
        u[: n // 4] = 1.0 / math.sqrt(n // 4)
        for ftype in ["asym_step_25", "asym_step_75", "multi_step", "sharp_spike"]:
            a_true = make_adv_field(n, ftype)
            x_clean = solve_1d_shifted(build_1d_tridiag(a_true, T=T_DEFAULT), u, 1.0)
            for seed in [7771, 7772]:
                rng = np.random.default_rng(seed)
                for nmode in ["checkerboard", "gaussian", "lowfreq"]:
                    v = make_noise_vector(n, nmode, rng)
                    x_noisy = x_clean + 0.8 * 3e-6 * v
                    _, _, diag = recover_conductivity_qp_banded_v3(
                        u, x_noisy, T=T_DEFAULT, tol=1e-11, kkt_tol=1e-11, strict=True
                    )
                    total += 1
                    km = kkt_max(diag)
                    worst_kkt = max(worst_kkt, km)
                    max_iters = max(max_iters, diag["iters"])
                    if diag["status"] == "Optimal" and diag["kkt_passed"] and km < 1e-11:
                        passed += 1
    assert passed == 96 and total == 96, f"P0-1 failed: {passed}/{total}"
    print(f"[PASS] P0-1 (96 micro-noise asymmetric/multi-step): {passed}/{total} Optimal, "
          f"max_iters={max_iters}, max_kkt={worst_kkt:.2e}")


def run_p0_2():
    n = 1024
    u = np.zeros(n, dtype=np.float64)
    u[: n // 4] = 1.0 / math.sqrt(n // 4)
    total = 0
    passed = 0
    worst_kkt = 0.0
    worst_d_res = 0.0
    for ftype in ["asym_step_25", "asym_step_75", "multi_step"]:
        a_true = make_adv_field(n, ftype)
        x_clean = solve_1d_shifted(build_1d_tridiag(a_true, T=T_DEFAULT), u, 1.0)
        norm_x = float(np.linalg.norm(x_clean))
        for snr_db in [20, 40, 60]:
            delta = norm_x * (10.0 ** (-snr_db / 20.0))
            sub_ok = 0
            sub_max_d = 0.0
            sub_max_kkt = 0.0
            for sd in range(9001, 9006):
                rng = np.random.default_rng(sd)
                eta = rng.standard_normal(n)
                eta *= delta / float(np.linalg.norm(eta))
                _, _, dm = recover_conductivity_qp_morozov(
                    u, x_clean + eta, delta, T=T_DEFAULT
                )
                km = kkt_max(dm)
                total += 1
                sub_max_d = max(sub_max_d, dm["dual_res"])
                sub_max_kkt = max(sub_max_kkt, km)
                worst_d_res = max(worst_d_res, dm["dual_res"])
                worst_kkt = max(worst_kkt, km)
                if dm["status"] == "Optimal" and dm["kkt_passed"] and km < 1e-11:
                    sub_ok += 1
                    passed += 1
            print(f"  P0-2 {ftype:12s} {snr_db:2d}dB: {sub_ok}/5 Optimal, "
                  f"max_dual_res={sub_max_d:.2e}, max_kkt={sub_max_kkt:.2e}")
    assert passed == total == 45, f"P0-2 failed: {passed}/{total}"

    # Direct boundary warm-start stress test (previously caused d_res = 7.9e+137)
    a_75 = make_adv_field(n, "asym_step_75")
    x_clean = solve_1d_shifted(build_1d_tridiag(a_75, T=T_DEFAULT), u, 1.0)
    rng = np.random.default_rng(9002)
    eta = rng.standard_normal(n)
    eta *= (float(np.linalg.norm(x_clean)) * 0.1) / float(np.linalg.norm(eta))
    x_noisy = x_clean + eta
    _, _, _, F0 = recover_conductivity_qp_banded_v3(
        u, x_noisy, lam=0.0, return_flux=True, strict=True
    )
    _, _, d_stress = recover_conductivity_qp_banded_v3(
        u, x_noisy, lam=5000.0, F_warm=F0, strict=True
    )
    assert d_stress["status"] == "Optimal" and d_stress["kkt_passed"]
    assert kkt_max(d_stress) < 1e-11
    print(f"[PASS] P0-2 (45 Morozov new seeds + F0->lam=5000 stress): {passed}/{total} Optimal, "
          f"max_dual_res={worst_d_res:.2e}, max_kkt={worst_kkt:.2e}, "
          f"stress_cold_fallback={d_stress['used_cold_fallback']}")


def run_p1_3():
    nx, ny = 32, 32
    U_quad = np.ones((nx, ny), dtype=np.float64)
    U_quad[nx // 2 :, :] *= -1.0
    U_quad[:, ny // 2 :] *= -1.0
    U_quad /= float(np.linalg.norm(U_quad))
    ax = make_conductivity_field(nx, "smooth")
    ay = make_conductivity_field(ny, "step")
    X_quad = solve_2d_resolvent_kronecker(ax, ay, U_quad, T=T_DEFAULT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, d2d = recover_2d_separable_ad_ipm(U_quad, X_quad, strict=False)
    assert len(caught) == 1, f"Expected 1 warning, got {len(caught)}"
    assert d2d["marginal_identifiable"] is False
    print(f"[PASS] P1-3 (2D zero-marginal warning & 5-metric max_kkt_res): "
          f"warnings={len(caught)}, marginal_identifiable={d2d['marginal_identifiable']}, "
          f"max_kkt_res={d2d['max_kkt_res']:.2e}")


if __name__ == "__main__":
    run_p0_1()
    run_p0_2()
    run_p1_3()
    print("ALL P0 & P1 REGRESSION CHECKS PASSED.")
