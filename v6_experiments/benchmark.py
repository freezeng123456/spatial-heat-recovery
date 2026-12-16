"""
Project 05 (spatial-heat-recovery) v6.1 Fortified Red-Team Benchmark Suite.

Verifies all v6.1 acceptance assertions:
1. Anti-inverse crime: 1D & 2D observations generated on 2x fine grids, downsampled, then noised.
2. 2D Weak Form Patch Test: ||M(u_exact) a_true - b||_2 / ||b||_2 < 1e-8 on piecewise-constant a_true.
3. 1D 20 dB composite conductivity with gradient stagnation point (5 seeds worst-case):
   - Identifiable region (|u'| > eps): rel_a <= 0.06
   - Global (stagnation point on constant plateau): rel_a <= 0.08
   - Noiseless limit: rel_a <= 1e-2
   - Monotonicity across 40 / 30 / 20 dB
4. 2D 20 dB circular & L-shaped piecewise-constant inclusions (24x24 grid, multi-seed):
   - Global rel_a <= 0.08
   - Inclusion interior mean relative error <= 0.08 (eliminates EIV attenuation bias)
   - Normal 10%-90% jump transition width <= 2.0 cells
5. Total runtime < 20s (single-threaded BLAS), writing full metrics to results.json.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import binary_erosion

from improved_algo import (
    build_2d_weak_form_p0,
    estimate_noise_mad4_1d,
    forward_1d_fvm,
    forward_2d_fvm,
    forward_and_jacobian_1d_fvm,
    forward_and_jacobian_2d_fvm,
    solve_1d_adjoint_bregman_tv,
    solve_2d_weak_p0_tv_admm,
)


def _rel_l2(a_rec: np.ndarray, a_true: np.ndarray) -> float:
    return float(np.linalg.norm(a_rec - a_true) / np.linalg.norm(a_true))


def _add_snr_noise(
    u_clean: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Add i.i.d. Gaussian noise at exact target SNR (in dB)."""
    u_rms = float(np.linalg.norm(u_clean) / np.sqrt(u_clean.size))
    sigma = u_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, sigma, size=u_clean.shape)
    return u_clean + noise, sigma


# =============================================================================
# Test 0: Exactness of 1D and 2D Adjoint / Jacobian (Sanity Check)
# =============================================================================

def verify_jacobians() -> Dict[str, float]:
    rng = np.random.default_rng(2026)

    # 1D Jacobian check
    n1 = 24
    a1 = 1.0 + 0.5 * rng.random(n1)
    f1 = np.ones(n1) * 5.0
    _, J1 = forward_and_jacobian_1d_fvm(a1, f1, u_left=0.2, u_right=-0.1)
    eps = 1e-6
    J1_fd = np.zeros_like(J1)
    for k in range(n1):
        ap = a1.copy()
        am = a1.copy()
        ap[k] += eps
        am[k] -= eps
        J1_fd[:, k] = (
            forward_1d_fvm(ap, f1, 0.2, -0.1) - forward_1d_fvm(am, f1, 0.2, -0.1)
        ) / (2.0 * eps)
    err_1d = float(np.linalg.norm(J1 - J1_fd) / np.linalg.norm(J1_fd))
    _frozen_assert((err_1d < 1e-7), 'err_1d < 1e-7', 80, (f"1D Jacobian mismatch: {err_1d}"))

    # 2D Jacobian check (6x6 grid)
    ny, nx = 6, 6
    a2 = 1.0 + 0.5 * rng.random((ny, nx))
    f2 = np.ones((ny, nx)) * 2.0
    bc = lambda x, y: 0.5 * x + 0.3 * y
    hx, hy = 1.0 / nx, 1.0 / ny
    xc = (np.arange(nx) + 0.5) * hx
    yc = (np.arange(ny) + 0.5) * hy
    _, J2 = forward_and_jacobian_2d_fvm(
        a2,
        f2,
        bc(np.zeros(ny), yc),
        bc(np.ones(ny), yc),
        bc(xc, np.zeros(nx)),
        bc(xc, np.ones(nx)),
    )
    J2_fd = np.zeros_like(J2)
    for k in range(ny * nx):
        ap = a2.ravel().copy()
        am = a2.ravel().copy()
        ap[k] += eps
        am[k] -= eps
        up = forward_2d_fvm(ap.reshape(ny, nx), f2, bc).ravel()
        um = forward_2d_fvm(am.reshape(ny, nx), f2, bc).ravel()
        J2_fd[:, k] = (up - um) / (2.0 * eps)
    err_2d = float(np.linalg.norm(J2 - J2_fd) / np.linalg.norm(J2_fd))
    _frozen_assert((err_2d < 1e-7), 'err_2d < 1e-7', 108, (f"2D Jacobian mismatch: {err_2d}"))

    return {"jac_1d_rel_err": err_1d, "jac_2d_rel_err": err_2d}


# =============================================================================
# Test 1: 2D Weak Form Exact-Interface Patch Test
# =============================================================================

def run_2d_patch_test() -> Dict[str, float]:
    """Verify ||M(u_exact) a_true - b||_2 / ||b||_2 < 1e-8 on piecewise-constant a_true.

    Analytical interface problem on (0, 1)^2 with jump across x = 0.5:
      a_true(x, y) = a1 (x < 0.5), a2 (x > 0.5)
      p(x) = x - 0.5 * x^2  (p'(0.5) = 0.5 != 0 -> non-zero interface flux)
      u_exact(x, y) = p(x)/a1 + 0.3*y                           for x <= 0.5
                    = p(0.5)/a1 + (p(x) - p(0.5))/a2 + 0.3*y    for x > 0.5
      -div(a_true grad u_exact) = -p''(x) = 1.0 = f(x, y) everywhere.
    """
    ny, nx = 24, 24
    a1, a2 = 1.0, 3.0
    xc = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    a_true = np.where(xc[None, :] < 0.5, a1, a2)
    a_true = np.broadcast_to(a_true, (ny, nx)).copy()

    def u_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        p = x - 0.5 * x * x
        p0 = 0.5 - 0.5 * 0.25
        return np.where(
            x <= 0.5,
            p / a1 + 0.3 * y,
            p0 / a1 + (p - p0) / a2 + 0.3 * y,
        )

    def f_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.ones_like(x, dtype=np.float64)

    M_full, b_full = build_2d_weak_form_p0(
        u_exact, f_exact, ny, nx, radii_cells=(2, 3), include_boundary_terms=True
    )
    rel_err_full = float(
        np.linalg.norm(M_full @ a_true.ravel() - b_full) / np.linalg.norm(b_full)
    )
    _frozen_assert((rel_err_full < 1e-8), 'rel_err_full < 1e-8', 151, (f"2D Patch Test failed: {rel_err_full:.3e} >= 1e-8"))

    # Ablation check: dropping cell-boundary terms must fail decisively
    M_nobnd, b_nobnd = build_2d_weak_form_p0(
        u_exact, f_exact, ny, nx, radii_cells=(2, 3), include_boundary_terms=False
    )
    rel_err_nobnd = float(
        np.linalg.norm(M_nobnd @ a_true.ravel() - b_nobnd) / np.linalg.norm(b_nobnd)
    )
    _frozen_assert((rel_err_nobnd > 1e-2), 'rel_err_nobnd > 1e-2', 160, (f"Patch Test ablation too small: {rel_err_nobnd:.3e}"))

    return {
        "patch_test_rel_err": rel_err_full,
        "patch_test_no_boundary_ablation_err": rel_err_nobnd,
    }


# =============================================================================
# Test 2: 1D Composite Conductivity with Gradient Stagnation Point
# =============================================================================

def _make_1d_composite_conductivity(x: np.ndarray) -> np.ndarray:
    """Composite conductivity: smooth ramp + sharp jumps + constant stagnation plateau."""
    a = np.empty_like(x, dtype=np.float64)
    m1 = x < 0.25
    m2 = (x >= 0.25) & (x < 0.75)
    m3 = x >= 0.75
    a[m1] = 2.0 - 0.3 * (x[m1] / 0.25)  # smooth region 2.0 -> 1.7
    a[m2] = 1.0                          # constant plateau containing u'(x*) = 0
    a[m3] = 1.8                          # sharp jump up
    return a


def _generate_1d_obs_2x_fine(
    n_coarse: int,
    f_func,
    u_left: float = 0.0,
    u_right: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 1D clean observations via 2x fine-grid forward solve + cell downsampling."""
    n_fine = 2 * n_coarse
    x_fine = (np.arange(n_fine, dtype=np.float64) + 0.5) / n_fine
    a_fine = _make_1d_composite_conductivity(x_fine)
    f_fine = f_func(x_fine)
    u_fine = forward_1d_fvm(a_fine, f_fine, u_left=u_left, u_right=u_right)

    u_clean = 0.5 * (u_fine[0::2] + u_fine[1::2])
    x_coarse = (np.arange(n_coarse, dtype=np.float64) + 0.5) / n_coarse
    a_true = _make_1d_composite_conductivity(x_coarse)
    f_coarse = f_func(x_coarse)
    return x_coarse, a_true, f_coarse, u_clean


def run_1d_redteam_suite() -> Dict[str, object]:
    n_coarse = 256
    f_func = lambda x: 60.0 * np.sin(4.0 * np.pi * x)
    x_c, a_true, f_c, u_clean = _generate_1d_obs_2x_fine(n_coarse, f_func, 0.0, 0.0)

    # Confirm genuine gradient stagnation points (u' = 0) inside the constant plateau [0.25, 0.75]
    du_dx = np.gradient(u_clean, 1.0 / n_coarse)
    plateau_mask = (x_c >= 0.25) & (x_c < 0.75)
    min_grad_plateau = float(np.min(np.abs(du_dx[plateau_mask])))
    max_grad = float(np.max(np.abs(du_dx)))
    _frozen_assert((min_grad_plateau < 0.05 * max_grad), 'min_grad_plateau < 0.05 * max_grad', 214, (f"Expected stagnation point inside plateau, got min|u'|={min_grad_plateau:.4f}"))

    # Identifiable region: |u'(x)| > 0.15 * max(|u'|)
    ident_mask = np.abs(du_dx) > 0.15 * max_grad

    # 2a. Noiseless limit (using 2x fine-grid downsampled observations)
    a_nl, _ = solve_1d_adjoint_bregman_tv(u_clean, f_c, 0.0, 0.0)
    err_nl_global = _rel_l2(a_nl, a_true)
    err_nl_ident = _rel_l2(a_nl[ident_mask], a_true[ident_mask])
    _frozen_assert((err_nl_global <= 1e-2), 'err_nl_global <= 1e-2', 225, (f"1D noiseless global rel_a {err_nl_global:.5f} > 1e-2"))

    # 2b. 5 independent seeds at 20 dB (worst-case assertions)
    seeds_5 = [101, 202, 303, 404, 505]
    seed_results_20: List[Dict[str, float]] = []
    for seed in seeds_5:
        rng = np.random.default_rng(seed)
        u_obs, sigma_true = _add_snr_noise(u_clean, 20.0, rng)
        sigma_est = estimate_noise_mad4_1d(u_obs)
        a_rec, info = solve_1d_adjoint_bregman_tv(u_obs, f_c, 0.0, 0.0)
        rel_g = _rel_l2(a_rec, a_true)
        rel_i = _rel_l2(a_rec[ident_mask], a_true[ident_mask])
        seed_results_20.append({
            "seed": seed,
            "rel_a_global": rel_g,
            "rel_a_ident": rel_i,
            "sigma_true": sigma_true,
            "sigma_est": sigma_est,
            "outer_iters": info["outer_iters"],
            "bregman_rounds": info["bregman_rounds_done"],
        })

    worst_global_20 = max(r["rel_a_global"] for r in seed_results_20)
    worst_ident_20 = max(r["rel_a_ident"] for r in seed_results_20)
    _frozen_assert((worst_ident_20 <= 0.06), 'worst_ident_20 <= 0.06', 249, (f"1D 20 dB worst ident rel_a {worst_ident_20:.4f} > 0.06"))
    _frozen_assert((worst_global_20 <= 0.08), 'worst_global_20 <= 0.08', 250, (f"1D 20 dB worst global rel_a {worst_global_20:.4f} > 0.08"))

    # 2c. Monotonicity across 40 dB, 30 dB, 20 dB
    snr_means: Dict[str, float] = {}
    for snr in (40.0, 30.0):
        errs = []
        for seed in (101, 202, 303):
            rng = np.random.default_rng(seed)
            u_obs, _ = _add_snr_noise(u_clean, snr, rng)
            a_rec, _ = solve_1d_adjoint_bregman_tv(u_obs, f_c, 0.0, 0.0)
            errs.append(_rel_l2(a_rec, a_true))
        snr_means[f"{int(snr)}dB"] = float(np.mean(errs))
    snr_means["20dB"] = float(np.mean([r["rel_a_global"] for r in seed_results_20[:3]]))

    _frozen_assert((err_nl_global < snr_means["40dB"] < snr_means["30dB"] < snr_means["20dB"]), 'err_nl_global < snr_means["40dB"] < snr_means["30dB"] < snr_means["20dB"]', 264, (f"1D SNR monotonicity violated: noiseless={err_nl_global:.5f}, "
        f"40dB={snr_means['40dB']:.5f}, 30dB={snr_means['30dB']:.5f}, 20dB={snr_means['20dB']:.5f}"))

    return {
        "noiseless_global_rel_a": err_nl_global,
        "noiseless_ident_rel_a": err_nl_ident,
        "snr_20db_worst_global_rel_a": worst_global_20,
        "snr_20db_worst_ident_rel_a": worst_ident_20,
        "snr_20db_seeds": seed_results_20,
        "snr_monotonicity_mean_rel_a": snr_means,
    }


# =============================================================================
# Test 3: 2D 20 dB Circular & L-Shaped Inclusions (24x24, Multi-Seed)
# =============================================================================

def _make_2d_circle_mask(ny: int, nx: int) -> np.ndarray:
    xc = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    yc = (np.arange(ny, dtype=np.float64) + 0.5) / ny
    X, Y = np.meshgrid(xc, yc)
    return ((X - 0.5) ** 2 + (Y - 0.5) ** 2) <= (0.25 ** 2)


def _make_2d_lshape_mask(ny: int, nx: int) -> np.ndarray:
    xc = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    yc = (np.arange(ny, dtype=np.float64) + 0.5) / ny
    X, Y = np.meshgrid(xc, yc)
    arm1 = (X >= 0.25) & (X <= 0.75) & (Y >= 0.25) & (Y <= 0.50)
    arm2 = (X >= 0.25) & (X <= 0.50) & (Y >= 0.50) & (Y <= 0.75)
    return arm1 | arm2


def _measure_transition_width_cells(
    a_rec: np.ndarray,
    mask_inc: np.ndarray,
    a_bg: float,
    a_inc: float,
) -> float:
    """Measure median normal 10%-90% jump transition width (in cell units) across interface."""
    sign = 1.0 if a_inc > a_bg else -1.0
    prof_field = sign * a_rec
    lo_val = sign * a_bg
    hi_val = sign * a_inc
    t10 = lo_val + 0.10 * (hi_val - lo_val)
    t90 = lo_val + 0.90 * (hi_val - lo_val)

    ny, nx = a_rec.shape
    widths: List[float] = []

    def _scan_line(prof: np.ndarray, m_line: np.ndarray) -> None:
        edges = np.where(m_line[:-1] != m_line[1:])[0]
        for e in edges:
            lo = max(0, e - 3)
            hi = min(prof.size, e + 5)
            seg = prof[lo:hi]
            m_seg = m_line[lo:hi]
            if m_seg[0] and not m_seg[-1]:
                seg = seg[::-1]
            x10 = None
            x90 = None
            for k in range(seg.size - 1):
                if x10 is None and seg[k] <= t10 <= seg[k + 1] and seg[k + 1] > seg[k]:
                    x10 = k + (t10 - seg[k]) / (seg[k + 1] - seg[k])
                if x90 is None and seg[k] <= t90 <= seg[k + 1] and seg[k + 1] > seg[k]:
                    x90 = k + (t90 - seg[k]) / (seg[k + 1] - seg[k])
            if x10 is not None and x90 is not None and x90 >= x10:
                widths.append(float(x90 - x10))

    for j in range(ny):
        if np.any(mask_inc[j, :]) and not np.all(mask_inc[j, :]):
            _scan_line(prof_field[j, :], mask_inc[j, :])
    for i in range(nx):
        if np.any(mask_inc[:, i]) and not np.all(mask_inc[:, i]):
            _scan_line(prof_field[:, i], mask_inc[:, i])

    return float(np.median(widths)) if widths else 999.0


def run_2d_redteam_suite() -> Dict[str, object]:
    ny, nx = 24, 24
    a_bg, a_inc = 2.0, 1.0
    bc_func = lambda x, y: np.zeros_like(x, dtype=np.float64)

    xc = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    yc = (np.arange(ny, dtype=np.float64) + 0.5) / ny
    X, Y = np.meshgrid(xc, yc)
    f_coarse = 100.0 * np.sin(4.0 * np.pi * X) * np.sin(4.0 * np.pi * Y)

    xcf = (np.arange(2 * nx, dtype=np.float64) + 0.5) / (2 * nx)
    ycf = (np.arange(2 * ny, dtype=np.float64) + 0.5) / (2 * ny)
    Xf, Yf = np.meshgrid(xcf, ycf)
    f_fine = 100.0 * np.sin(4.0 * np.pi * Xf) * np.sin(4.0 * np.pi * Yf)

    shapes = {
        "circle": _make_2d_circle_mask(ny, nx),
        "lshape": _make_2d_lshape_mask(ny, nx),
    }
    seeds = [11, 22, 33]
    results: Dict[str, object] = {}

    for name, mask_c in shapes.items():
        a_true_c = np.where(mask_c, a_inc, a_bg)
        # Anti-inverse crime: solve forward PDE on 2x refined fine grid (48x48) then downsample
        a_true_f = np.repeat(np.repeat(a_true_c, 2, axis=0), 2, axis=1)
        u_fine = forward_2d_fvm(a_true_f, f_fine, bc_func)
        u_clean = 0.25 * (
            u_fine[0::2, 0::2]
            + u_fine[1::2, 0::2]
            + u_fine[0::2, 1::2]
            + u_fine[1::2, 1::2]
        )
        mask_interior = binary_erosion(mask_c)

        seed_records: List[Dict[str, float]] = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            u_obs, sigma_true = _add_snr_noise(u_clean, 20.0, rng)
            a_rec, info = solve_2d_weak_p0_tv_admm(
                u_obs,
                f_coarse,
                bc_func,
                radii_cells=(2, 3),
                ols_steps=5,
                return_warm=True,
            )
            a_warm = info["a_warm"]
            rel_global = _rel_l2(a_rec, a_true_c)
            warm_inc_mean = float(np.mean(a_warm[mask_interior]))
            inc_mean_rec = float(np.mean(a_rec[mask_interior]))
            inc_mean_rel_err = abs(inc_mean_rec - a_inc) / a_inc
            warm_inc_rel_err = abs(warm_inc_mean - a_inc) / a_inc
            trans_width = _measure_transition_width_cells(a_rec, mask_c, a_bg, a_inc)

            seed_records.append({
                "seed": seed,
                "rel_a_global": rel_global,
                "warm_inc_interior_mean": warm_inc_mean,
                "warm_inc_interior_rel_err": warm_inc_rel_err,
                "inc_interior_mean": inc_mean_rec,
                "inc_interior_mean_rel_err": inc_mean_rel_err,
                "transition_width_cells": trans_width,
                "ols_steps_done": float(info["ols_steps_done"]),
                "sigma_true": sigma_true,
                "sigma_est": float(info["sigma_hat"]),
            })

            _frozen_assert((rel_global <= 0.08), 'rel_global <= 0.08', 413, (f"2D {name} seed={seed} global rel_a {rel_global:.4f} > 0.08"))
            _frozen_assert((inc_mean_rel_err <= 0.08), 'inc_mean_rel_err <= 0.08', 416, (f"2D {name} seed={seed} inc_interior_mean_rel_err {inc_mean_rel_err:.4f} > 0.08"))
            _frozen_assert((trans_width <= 2.0), 'trans_width <= 2.0', 419, (f"2D {name} seed={seed} transition_width {trans_width:.3f} > 2.0 cells"))

        results[name] = {
            "worst_rel_a_global": max(r["rel_a_global"] for r in seed_records),
            "worst_inc_interior_mean_rel_err": max(
                r["inc_interior_mean_rel_err"] for r in seed_records
            ),
            "worst_transition_width_cells": max(
                r["transition_width_cells"] for r in seed_records
            ),
            "seeds": seed_records,
        }

    return results


def main() -> None:
    t0 = time.perf_counter()

    jac_res = verify_jacobians()
    patch_res = run_2d_patch_test()
    res_1d = run_1d_redteam_suite()
    res_2d = run_2d_redteam_suite()

    elapsed = time.perf_counter() - t0
    _frozen_assert((elapsed < 20.0), 'elapsed < 20.0', 446, (f"Total runtime {elapsed:.2f}s exceeded 20s limit"))

    summary = {
        "version": "v6.1",
        "elapsed_seconds": elapsed,
        "all_assertions_passed": True,
        "jacobian_checks": jac_res,
        "patch_test_2d": patch_res,
        "benchmark_1d": res_1d,
        "benchmark_2d": res_2d,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"=== v6.1 Red-Team Benchmark PASSED in {elapsed:.2f}s ===")
    print(
        f"2D Patch Test rel_err       : {patch_res['patch_test_rel_err']:.3e} "
        f"(no-boundary ablation: {patch_res['patch_test_no_boundary_ablation_err']:.3e})"
    )
    print(
        f"1D 20 dB (5-seed worst)     : ident={res_1d['snr_20db_worst_ident_rel_a']:.4f}, "
        f"global={res_1d['snr_20db_worst_global_rel_a']:.4f}, "
        f"noiseless={res_1d['noiseless_global_rel_a']:.5f}"
    )
    print(f"1D SNR monotonicity         : {res_1d['snr_monotonicity_mean_rel_a']}")
    for shape in ("circle", "lshape"):
        s = res_2d[shape]
        print(
            f"2D 20 dB {shape:6s} (worst)     : rel_a={s['worst_rel_a_global']:.4f}, "
            f"inc_int_err={s['worst_inc_interior_mean_rel_err']:.4f}, "
            f"width={s['worst_transition_width_cells']:.3f} cells"
        )
    print(f"Saved full results to: {out_path}")



# === FROZEN THRESHOLD NON-ABORTING RECORDER (ADDED BY VERIFICATION AUDIT) ===
_FROZEN_V6_CHECKS = []

def _frozen_assert(cond, expr_src, line_no, msg=""):
    passed = bool(cond)
    _FROZEN_V6_CHECKS.append({
        "name": f"frozen_v6_assert_L{line_no}",
        "category": "frozen_v6_threshold",
        "threshold": expr_src,
        "actual": passed,
        "passed": passed,
        "detail": str(msg) if msg else expr_src,
    })

def _run_with_audit():
    import json as _json
    from pathlib import Path as _Path
    main()
    _res_path = _Path(__file__).resolve().parent / "results.json"
    _data = {}
    if _res_path.exists():
        try:
            _data = _json.loads(_res_path.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    import original_baseline_audit as _oba
    _audit = _oba.run_audit()
    _f_pass = sum(1 for c in _FROZEN_V6_CHECKS if c["passed"])
    _f_tot = len(_FROZEN_V6_CHECKS)
    _a_chks = _audit.get("checks", [])
    _a_pass = sum(1 for c in _a_chks if c.get("passed"))
    _a_tot = len(_a_chks)
    _align_chk = next((c for c in _a_chks if c.get("name") == "original_problem_alignment"), None)
    _aligned = bool(_align_chk["passed"]) if _align_chk is not None else None
    _data["frozen_v6_checks"] = _FROZEN_V6_CHECKS
    _data["original_baseline_audit"] = _audit
    _data["verification_summary"] = {
        "frozen_v6_passed": _f_pass,
        "frozen_v6_failed": _f_tot - _f_pass,
        "frozen_v6_total": _f_tot,
        "audit_passed": _a_pass,
        "audit_failed": _a_tot - _a_pass,
        "audit_total": _a_tot,
        "original_problem_aligned": _aligned,
        "frozen_v6_failed_names": [c["name"] for c in _FROZEN_V6_CHECKS if not c["passed"]],
        "audit_failed_names": [c["name"] for c in _a_chks if not c.get("passed")],
    }
    _res_path.write_text(_json.dumps(_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[AUDIT] frozen_v6={_f_pass}/{_f_tot}, audit={_a_pass}/{_a_tot}, aligned={_aligned} -> {_res_path}")
# === END VERIFICATION AUDIT HELPER ===

if __name__ == "__main__":
    _run_with_audit()
