"""
05_spatial-heat-recovery (v3): Accelerated 1D Banded Mehrotra IPM,
Noise-Robust Morozov Discrepancy Principle, and 2D Separable
Kronecker Talbot-IPM Prototype.

Implemented Algorithms:
  1. 1D Banded Mehrotra IPM v3 (`recover_conductivity_qp_banded_v3`):
     - O(n) warm-start from balanced prefix-sum flux (with automatic
       strictly feasible interior fallback under heavy noise).
     - Preallocated Fortran-contiguous pentadiagonal normal equations
       solved in-place via LAPACK `dpbtrf` / `dpbtrs` (with sparse
       `splu` fallback).
     - Exploits linearity A1 v1 + A2 v2 = L(v1 - v2) + a_min v1 - a_max v2
       to halve Laplacian evaluations, with adaptive Mehrotra centering
       and strict KKT verification (residuals < 1e-11).
     - Supports optional H^1 Tikhonov penalty 0.5 * lam * ||D x||_2^2
       whose Hessian lam * L^2 preserves exact pentadiagonal O(n) structure.
  2. 1D Noise-Robust Recovery:
     - `recover_conductivity_one`: Unconstrained mass-conserving LS baseline.
     - `recover_conductivity_tikhonov_morozov`: Unconstrained H^1 Tikhonov
       with Morozov discrepancy principle.
     - `recover_conductivity_qp_morozov`: Monotone flux cone QP + H^1
       Tikhonov selected via warm-started Morozov discrepancy principle.
  3. 1D Contour Integration (preserved from v2):
     - `local_heat_exact_eigh`: Exact tridiagonal eigendecomposition.
     - `local_heat_parabolic_79`: 79-point parabolic contour baseline.
     - `local_heat_talbot_fewpole`: Weideman (2006) even-order Talbot
       contour strictly enforcing even n_poles in [4, 20].
  4. 2D Separable Spatial Heat Recovery Prototype:
     - `recover_2d_separable_ad_ipm`: Alternating-direction / Neumann
       marginal 1D Banded IPM v3 recovery for separable M_2D = I x Mx + My x I.
     - `local_heat_2d_kronecker_talbot`: 1D spectral transform along y +
       batched complex Thomas tridiagonal solves along x (all poles at once).
     - `local_heat_2d_sparse_p79` & `local_heat_2d_sparse_talbot`: General
       2D sparse direct (`spsolve`) baselines.
     - `local_heat_2d_exact` & `local_heat_2d_nonseparable_expm`: Exact
       2D ground-truth evaluators (separable and general non-separable).
"""
import math
import warnings
import numpy as np
from scipy.linalg import (
    cholesky_banded,
    cho_solve_banded,
    eigh_tridiagonal,
    solve_banded,
)
from scipy.linalg.lapack import dpbtrf, dpbtrs
import scipy.sparse as sp
import scipy.sparse.linalg as spla

T_DEFAULT = 0.08
MIN_A = 0.3
MAX_A = 3.0


# ---------------------------------------------------------------------------
# 1D Operators & Helpers
# ---------------------------------------------------------------------------

def build_1d_tridiag(edges, T=T_DEFAULT):
    """Build banded 1D finite-volume diffusion operator M = T*n^2*D^T diag(a) D."""
    edges = np.asarray(edges, dtype=np.float64)
    n = len(edges) + 1
    c = edges * (T * n * n)
    B = np.zeros((3, n), dtype=np.float64)
    B[0, 1:] = -c
    B[2, :-1] = -c
    B[1] = np.r_[0.0, c] + np.r_[c, 0.0]
    return B


def solve_1d_shifted(M, rhs, z):
    """Solve (M + z I) x = rhs for tridiagonal banded M in O(n) time."""
    dtype = np.result_type(
        M.dtype, np.complex128 if np.iscomplexobj(z) else np.float64
    )
    B = M.astype(dtype, copy=True)
    B[1] += z
    return solve_banded((1, 1), B, rhs, overwrite_ab=True, check_finite=False)


def prefix_sum_balanced(a):
    """Compute cumulative flux F_i = sum_{k=0}^i a_k balanced from both ends."""
    n = len(a)
    f = np.cumsum(a)[:-1]
    m = n // 2
    if n > 2:
        f[m:] = -np.cumsum(a[::-1])[n - m - 2::-1]
    return f


def _apply_L(v):
    """Apply 1D Dirichlet Laplacian L = D D^T to vector v of length m."""
    out = 2.0 * v
    if len(v) > 1:
        out[:-1] -= v[1:]
        out[1:] -= v[:-1]
    return out


def _apply_L_into(v, out):
    """In-place 1D Dirichlet Laplacian out = L v."""
    np.multiply(v, 2.0, out=out)
    if len(v) > 1:
        out[:-1] -= v[1:]
        out[1:] -= v[:-1]
    return out


def _apply_DT(F):
    """Apply transpose of forward difference D^T to flux vector F of length n-1."""
    n = len(F) + 1
    out = np.empty(n, dtype=np.float64)
    out[0] = F[0]
    if n > 2:
        out[1:-1] = F[1:] - F[:-1]
    out[-1] = -F[-1]
    return out


def _solve_kkt_splu_fallback(m, alpha_min, alpha_max, w1, w2, rhs, lam=0.0):
    """Sparse LU fallback for SPD normal equations K dF = rhs."""
    diags_L = [-np.ones(m - 1), np.full(m, 2.0), -np.ones(m - 1)]
    L = sp.diags(diags_L, [-1, 0, 1], shape=(m, m), format="csc")
    I_m = sp.eye(m, format="csc")
    A1 = L + alpha_min * I_m
    A2 = -(L + alpha_max * I_m)
    K = (
        L
        + A1 @ sp.diags(w1, 0, format="csc") @ A1
        + A2 @ sp.diags(w2, 0, format="csc") @ A2
    )
    if lam > 0.0:
        K = K + lam * (L @ L)
    lu = spla.splu(K.tocsc())
    return lu.solve(rhs), lu


def _flux_to_conductivity(F, x_proj, scale, a_min=MIN_A, a_max=MAX_A):
    """Recover clipped face conductivity a = F / (scale * (x_i - x_{i+1}))."""
    dx = x_proj[:-1] - x_proj[1:]
    denom = dx * scale
    a_rec = np.where(np.abs(denom) > 1e-18, F / denom, 0.5 * (a_min + a_max))
    return np.clip(a_rec, a_min, a_max)


# ---------------------------------------------------------------------------
# 1D Recovery Baselines (v2 preserved for direct comparison)
# ---------------------------------------------------------------------------

def recover_conductivity_one(u, x_noisy, T=T_DEFAULT, a_min=MIN_A, a_max=MAX_A):
    """Unconstrained mass-conserving least-squares baseline (`one`)."""
    u = np.asarray(u, dtype=np.float64)
    x_noisy = np.asarray(x_noisy, dtype=np.float64)
    n = len(u)
    x_shift = x_noisy + float(np.mean(u - x_noisy))
    F_raw = prefix_sum_balanced(u - x_shift)
    a_est = _flux_to_conductivity(F_raw, x_shift, T * n * n, a_min, a_max)
    return a_est, {"status": "UnprojectedBaseline", "x_proj": x_shift}


def recover_conductivity_qp_banded(
    u,
    x_noisy,
    T=T_DEFAULT,
    a_min=MIN_A,
    a_max=MAX_A,
    tol=1e-11,
    rel_gap_tol=1e-8,
    kkt_tol=1e-10,
    max_iter=80,
    strict=True,
):
    """v2 Banded Primal-Dual Mehrotra IPM (preserved verbatim as v2 baseline)."""
    u = np.asarray(u, dtype=np.float64)
    x_noisy = np.asarray(x_noisy, dtype=np.float64)
    n = len(u)
    m = n - 1
    if m < 1:
        raise ValueError("Grid size n must be at least 2.")

    scale = float(T) * n * n
    alpha_min = 1.0 / (scale * a_max)
    alpha_max = 1.0 / (scale * a_min)
    d1 = 2.0 + alpha_min
    d2 = 2.0 + alpha_max

    b = u[:-1] - u[1:]
    r = u - x_noisy
    c = -(r[:-1] - r[1:])

    alpha_mid = 0.5 * (alpha_min + alpha_max)
    B_init = np.zeros((3, m), dtype=np.float64)
    B_init[0, 1:] = -1.0
    B_init[1, :] = 2.0 + alpha_mid
    B_init[2, :-1] = -1.0
    F = solve_banded((1, 1), B_init, b, overwrite_ab=True, check_finite=False)

    def A1v(v):
        return _apply_L(v) + alpha_min * v

    def A2v(v):
        return -(_apply_L(v) + alpha_max * v)

    s1 = np.maximum(b - A1v(F), 1e-6)
    s2 = np.maximum(-b - A2v(F), 1e-6)
    y1 = np.full(m, 1e-3, dtype=np.float64)
    y2 = np.full(m, 1e-3, dtype=np.float64)

    ab = np.zeros((3, m), dtype=np.float64)
    norm_b = max(float(np.linalg.norm(b)), 1.0)
    norm_c = max(float(np.linalg.norm(c)), 1.0)

    def max_step(v, dv):
        idx = dv < 0.0
        if not np.any(idx):
            return 1.0
        return min(1.0, float(np.min(-v[idx] / dv[idx])))

    status = "MaxIter"
    used_splu_fallback = False
    iters = 0
    p_res = d_res = gap = p_viol = math.inf

    for it in range(1, max_iter + 1):
        iters = it
        LF = _apply_L(F)
        A1F = LF + alpha_min * F
        A2F = -(LF + alpha_max * F)

        rp1 = A1F + s1 - b
        rp2 = A2F + s2 + b
        rd = LF + c + A1v(y1) + A2v(y2)

        p_res = math.hypot(float(np.linalg.norm(rp1)), float(np.linalg.norm(rp2))) / norm_b
        d_res = float(np.linalg.norm(rd)) / norm_c
        gap = float(np.dot(s1, y1) + np.dot(s2, y2))
        mu = gap / (2.0 * m)
        p_viol = max(float(np.max(A1F - b)), float(np.max(A2F + b)), 0.0)

        x_cur = u - _apply_DT(F)
        obj_cur = 0.5 * float(np.sum((x_cur - x_noisy) ** 2))
        rel_gap = gap / max(obj_cur, 1e-30)

        if max(p_res, d_res, gap, p_viol) <= tol and rel_gap <= rel_gap_tol:
            status = "Optimal"
            break

        w1 = y1 / s1
        w2 = y2 / s2

        diag = np.full(m, 2.0, dtype=np.float64)
        diag += (d1 * d1) * w1 + (d2 * d2) * w2
        if m > 1:
            diag[1:] += w1[:-1] + w2[:-1]
            diag[:-1] += w1[1:] + w2[1:]
            sup1 = np.full(m - 1, -1.0, dtype=np.float64)
            sup1 -= d1 * (w1[:-1] + w1[1:]) + d2 * (w2[:-1] + w2[1:])
        if m > 2:
            sup2 = w1[1:-1] + w2[1:-1]

        cb = None
        lu_fallback = None
        reg = 0.0
        for _ in range(8):
            ab.fill(0.0)
            if m > 2:
                ab[0, 2:] = sup2
            if m > 1:
                ab[1, 1:] = sup1
            ab[2, :] = diag + reg
            try:
                cb = cholesky_banded(
                    ab, lower=False, overwrite_ab=False, check_finite=False
                )
                break
            except np.linalg.LinAlgError:
                reg = 1e-13 if reg == 0.0 else reg * 100.0

        rc1_aff = s1 * y1
        rc2_aff = s2 * y2
        rhs_aff = (
            -rd
            - A1v((y1 * rp1 - rc1_aff) / s1)
            - A2v((y2 * rp2 - rc2_aff) / s2)
        )

        if cb is not None:
            dF_aff = cho_solve_banded((cb, False), rhs_aff, check_finite=False)
        else:
            try:
                dF_aff, lu_fallback = _solve_kkt_splu_fallback(
                    m, alpha_min, alpha_max, w1, w2, rhs_aff
                )
                used_splu_fallback = True
            except Exception:
                status = "FactorizationFailed"
                break

        ds1_aff = -rp1 - A1v(dF_aff)
        ds2_aff = -rp2 - A2v(dF_aff)
        dy1_aff = (-rc1_aff - y1 * ds1_aff) / s1
        dy2_aff = (-rc2_aff - y2 * ds2_aff) / s2

        a_p_aff = min(max_step(s1, ds1_aff), max_step(s2, ds2_aff))
        a_d_aff = min(max_step(y1, dy1_aff), max_step(y2, dy2_aff))
        mu_aff = (
            float(np.dot(s1 + a_p_aff * ds1_aff, y1 + a_d_aff * dy1_aff))
            + float(np.dot(s2 + a_p_aff * ds2_aff, y2 + a_d_aff * dy2_aff))
        ) / (2.0 * m)
        sigma = (mu_aff / max(mu, 1e-30)) ** 3
        sigma = min(max(sigma, 1e-4), 0.5)

        rc1 = s1 * y1 + ds1_aff * dy1_aff - sigma * mu
        rc2 = s2 * y2 + ds2_aff * dy2_aff - sigma * mu
        rhs = -rd - A1v((y1 * rp1 - rc1) / s1) - A2v((y2 * rp2 - rc2) / s2)

        if cb is not None:
            dF = cho_solve_banded((cb, False), rhs, check_finite=False)
        else:
            dF = lu_fallback.solve(rhs)

        ds1 = -rp1 - A1v(dF)
        ds2 = -rp2 - A2v(dF)
        dy1 = (-rc1 - y1 * ds1) / s1
        dy2 = (-rc2 - y2 * ds2) / s2

        tau = 0.995
        a_p = min(1.0, tau * min(max_step(s1, ds1), max_step(s2, ds2)))
        a_d = min(1.0, tau * min(max_step(y1, dy1), max_step(y2, dy2)))

        F += a_p * dF
        s1 += a_p * ds1
        s2 += a_p * ds2
        y1 += a_d * dy1
        y2 += a_d * dy2

    LF = _apply_L(F)
    A1F = LF + alpha_min * F
    A2F = -(LF + alpha_max * F)
    rp1 = A1F + s1 - b
    rp2 = A2F + s2 + b
    rd = LF + c + A1v(y1) + A2v(y2)

    p_res = math.hypot(float(np.linalg.norm(rp1)), float(np.linalg.norm(rp2))) / norm_b
    d_res = float(np.linalg.norm(rd)) / norm_c
    gap = float(np.dot(s1, y1) + np.dot(s2, y2))
    p_viol = max(float(np.max(A1F - b)), float(np.max(A2F + b)), 0.0)

    x_proj = u - _apply_DT(F)
    mass_res = float(abs(np.sum(x_proj) - np.sum(u)))

    kkt_passed = (
        status == "Optimal"
        and np.isfinite(p_res)
        and np.isfinite(d_res)
        and np.isfinite(gap)
        and np.isfinite(p_viol)
        and p_res <= kkt_tol
        and p_viol <= kkt_tol
        and d_res <= kkt_tol
        and gap <= kkt_tol
        and mass_res <= kkt_tol
    )

    if not kkt_passed:
        if status == "Optimal":
            status = "KKTCheckFailed"
        if strict:
            raise RuntimeError(
                f"v2 Banded QP KKT failed (status={status}, iters={iters}, "
                f"p_res={p_res:.3e}, d_res={d_res:.3e}, gap={gap:.3e})"
            )

    a_rec = _flux_to_conductivity(F, x_proj, scale, a_min, a_max)
    diag = {
        "status": status,
        "kkt_passed": bool(kkt_passed),
        "iters": int(iters),
        "primal_res": float(p_res),
        "primal_viol": float(p_viol),
        "dual_res": float(d_res),
        "duality_gap": float(gap),
        "mass_res": float(mass_res),
        "obj_val": float(0.5 * np.sum((x_proj - x_noisy) ** 2)),
        "used_splu_fallback": bool(used_splu_fallback),
    }
    return a_rec, x_proj, diag


# ---------------------------------------------------------------------------
# 1D v3 Accelerated Banded Mehrotra IPM (with optional H^1 Tikhonov lam)
# ---------------------------------------------------------------------------

def _solve_midpoint_flux(m, alpha_min, alpha_max, b):
    """Strictly feasible interior midpoint flux F_mid solving (L + alpha_mid I) F = b."""
    alpha_mid = 0.5 * (alpha_min + alpha_max)
    B_init = np.zeros((3, m), dtype=np.float64)
    if m > 1:
        B_init[0, 1:] = -1.0
        B_init[2, :-1] = -1.0
    B_init[1, :] = 2.0 + alpha_mid
    return solve_banded((1, 1), B_init, b, overwrite_ab=True, check_finite=False)


def recover_conductivity_qp_banded_v3(
    u,
    x_noisy,
    T=T_DEFAULT,
    a_min=MIN_A,
    a_max=MAX_A,
    lam=0.0,
    F_warm=None,
    tol=1e-11,
    rel_gap_tol=1e-8,
    kkt_tol=1e-11,
    max_iter=80,
    strict=True,
    return_flux=False,
):
    """
    v3 Accelerated Banded Primal-Dual Mehrotra IPM for the 1D monotone flux
    cone QP (with optional H^1 Tikhonov penalty 0.5 * lam * ||D x||_2^2):

        min_{F in R^{n-1}} 0.5 ||(u - D^T F) - x_noisy||_2^2
                           + 0.5 * lam * ||D(u - D^T F)||_2^2
        s.t.  (L + alpha_min I) F <= b,
             -(L + alpha_max I) F <= -b.

    Because D(u - D^T F) = b - L F, the H^1 penalty adds lam * L^2 to the
    Hessian, which is pentadiagonal and preserves exact O(n) complexity via
    in-place Fortran-order LAPACK `dpbtrf` / `dpbtrs`.

    Includes strict interior pull-back checks on warm starts, gap-collapse
    safeguarding, Jacobi-equilibrated normal equations with iterative
    refinement under ill-conditioning, and automatic cold-start fallback to
    the strictly feasible midpoint `F_mid` whenever warm-start fails to reach
    `status == "Optimal"` with verified KKT residuals.
    """
    u = np.asarray(u, dtype=np.float64)
    x_noisy = np.asarray(x_noisy, dtype=np.float64)
    n = len(u)
    m = n - 1
    if m < 1:
        raise ValueError("Grid size n must be at least 2.")

    lam = float(lam)
    scale = float(T) * n * n
    alpha_min = 1.0 / (scale * a_max)
    alpha_max = 1.0 / (scale * a_min)
    d1 = 2.0 + alpha_min
    d2 = 2.0 + alpha_max
    d1_sq = d1 * d1
    d2_sq = d2 * d2

    b = u[:-1] - u[1:]
    r = u - x_noisy
    c = -(r[:-1] - r[1:])
    if lam > 0.0:
        Lb = _apply_L(b)
        c = c - lam * Lb

    norm_b = max(float(np.linalg.norm(b)), 1.0)
    norm_c = max(float(np.linalg.norm(c)), 1.0)
    const_obj = 0.5 * float(np.dot(r, r))
    if lam > 0.0:
        const_obj += 0.5 * lam * float(np.dot(b, b))

    # Preallocated Fortran-contiguous banded matrix & work buffers
    ab = np.zeros((3, m), dtype=np.float64, order="F")
    LF = np.empty(m, dtype=np.float64)
    tmp1 = np.empty(m, dtype=np.float64)
    tmp2 = np.empty(m, dtype=np.float64)
    LdF = np.empty(m, dtype=np.float64)
    rhs_buf = np.empty(m, dtype=np.float64)
    L2F = np.empty(m, dtype=np.float64) if lam > 0.0 else None
    w1 = np.empty(m, dtype=np.float64)
    w2 = np.empty(m, dtype=np.float64)
    w_sum = np.empty(m, dtype=np.float64)
    dw = np.empty(m, dtype=np.float64)

    def max_step_pair(v1, dv1, v2, dv2):
        a = 1.0
        n1 = dv1 < 0.0
        if np.any(n1):
            a = min(a, float(np.min(-v1[n1] / dv1[n1])))
        n2 = dv2 < 0.0
        if np.any(n2):
            a = min(a, float(np.min(-v2[n2] / dv2[n2])))
        return a

    def assemble_ab_unscaled(reg_val):
        ab[0, 0] = 0.0
        if m > 1:
            ab[0, 1] = 0.0
            ab[1, 0] = 0.0
        if m > 2:
            ab[0, 2:] = w_sum[1:-1]
            if lam > 0.0:
                ab[0, 2:] += lam
        if m > 1:
            ab[1, 1:] = -1.0
            ab[1, 1:] -= dw[:-1]
            ab[1, 1:] -= dw[1:]
            if lam > 0.0:
                ab[1, 1:] -= 4.0 * lam
        ab[2, :] = 2.0 + reg_val
        ab[2, :] += d1_sq * w1
        ab[2, :] += d2_sq * w2
        if m > 1:
            ab[2, 1:] += w_sum[:-1]
            ab[2, :-1] += w_sum[1:]
        if lam > 0.0:
            ab[2, :] += 6.0 * lam
            ab[2, 0] -= lam
            ab[2, -1] -= lam

    def run_ipm_pass(F_init, is_warm):
        F = np.array(F_init, dtype=np.float64, copy=True)
        _apply_L_into(F, LF)
        A1F = LF + alpha_min * F
        A2F = -(LF + alpha_max * F)
        s1_raw = b - A1F
        s2_raw = -b - A2F
        max_viol0 = max(float(np.max(-s1_raw)), float(np.max(-s2_raw)), 0.0)

        if is_warm and lam == 0.0:
            s_floor = max(max_viol0 * 2.0, 1e-6)
            dalpha = max(alpha_max - alpha_min, 1e-12)
            grad0 = float(np.linalg.norm(LF + c))
            y_init = max(min(max(max_viol0, grad0 / math.sqrt(m)), 1e-3), 1e-6)
            y_init = min(y_init, 1e-4 / (dalpha * math.sqrt(m) + 1e-12))
        else:
            s_floor = max(max_viol0 * 2.0, 1e-5 if lam > 0.0 else 1e-6)
            y_init = max(1e-3, min(1.0, 1e-2 * norm_c / math.sqrt(m)))

        s1 = np.maximum(s1_raw, s_floor)
        s2 = np.maximum(s2_raw, s_floor)
        y1 = np.full(m, y_init, dtype=np.float64)
        y2 = np.full(m, y_init, dtype=np.float64)

        status = "MaxIter"
        used_splu_fallback = False
        iters = 0
        p_res = d_res = gap = p_viol = math.inf
        stagnant_steps = 0
        prev_d_res = math.inf

        for it in range(1, max_iter + 1):
            iters = it
            if it > 1:
                _apply_L_into(F, LF)
                A1F = LF + alpha_min * F
                A2F = -(LF + alpha_max * F)

            rp1 = A1F + s1 - b
            rp2 = A2F + s2 + b
            np.subtract(y1, y2, out=tmp1)
            _apply_L_into(tmp1, tmp2)
            rd = LF + c + tmp2 + alpha_min * y1 - alpha_max * y2
            if lam > 0.0:
                _apply_L_into(LF, L2F)
                rd += lam * L2F

            p_res = math.sqrt(float(np.dot(rp1, rp1)) + float(np.dot(rp2, rp2))) / norm_b
            d_res = math.sqrt(float(np.dot(rd, rd))) / norm_c
            gap = float(np.dot(s1, y1) + np.dot(s2, y2))
            if not (math.isfinite(p_res) and math.isfinite(d_res) and math.isfinite(gap)):
                status = "Diverged"
                break
            if d_res > 1e12 or gap > 1e12:
                status = "Diverged"
                break

            mu = gap / (2.0 * m)
            p_viol = max(float(np.max(A1F - b)), float(np.max(A2F + b)), 0.0)

            obj_cur = 0.5 * float(np.dot(F, LF)) + float(np.dot(c, F)) + const_obj
            if lam > 0.0:
                obj_cur += 0.5 * lam * float(np.dot(LF, LF))
            rel_gap = gap / max(abs(obj_cur), 1e-30)

            if max(p_res, d_res, gap, p_viol) <= tol and rel_gap <= rel_gap_tol:
                status = "Optimal"
                break

            # Detect early gap-collapse with dual-residual stagnation on warm starts
            if is_warm and it >= 12:
                if gap < min(tol * 1e-2, 1e-13) and d_res > 5.0 * tol:
                    if d_res >= 0.9 * prev_d_res:
                        stagnant_steps += 1
                    else:
                        stagnant_steps = 0
                    if stagnant_steps >= 3:
                        status = "WarmStartStagnated"
                        break
            prev_d_res = d_res

            np.divide(y1, s1, out=w1)
            np.divide(y2, s2, out=w2)
            np.add(w1, w2, out=w_sum)
            np.multiply(w1, d1, out=dw)
            dw[:] += d2 * w2

            max_w = float(np.max(w_sum))
            if not math.isfinite(max_w):
                status = "Diverged"
                break

            use_scaled = max_w >= 1e9
            cb = None
            lu_fallback = None
            inv_sqrt_d = None
            diag_k = None
            sup1_k = None
            sup2_k = None
            reg_s = 0.0
            info = -1

            if not use_scaled:
                assemble_ab_unscaled(0.0)
                cb, info = dpbtrf(ab, lower=0, overwrite_ab=1)
                if info != 0:
                    use_scaled = True

            if use_scaled:
                diag_k = 2.0 + d1_sq * w1 + d2_sq * w2
                if m > 1:
                    diag_k[1:] += w_sum[:-1]
                    diag_k[:-1] += w_sum[1:]
                if lam > 0.0:
                    diag_k += 6.0 * lam
                    diag_k[0] -= lam
                    diag_k[-1] -= lam
                inv_sqrt_d = 1.0 / np.sqrt(np.maximum(diag_k, 1e-30))
                if m > 1:
                    sup1_k = -1.0 - dw[:-1] - dw[1:]
                    if lam > 0.0:
                        sup1_k -= 4.0 * lam
                if m > 2:
                    sup2_k = w_sum[1:-1] + (lam if lam > 0.0 else 0.0)

                def assemble_scaled(rv):
                    ab[0, 0] = 0.0
                    if m > 1:
                        ab[0, 1] = 0.0
                        ab[1, 0] = 0.0
                        ab[1, 1:] = sup1_k * (inv_sqrt_d[:-1] * inv_sqrt_d[1:])
                    if m > 2:
                        ab[0, 2:] = sup2_k * (inv_sqrt_d[:-2] * inv_sqrt_d[2:])
                    ab[2, :] = 1.0 + rv

                assemble_scaled(0.0)
                cb, info = dpbtrf(ab, lower=0, overwrite_ab=1)
                if info != 0:
                    reg_s = 1e-13
                    for _ in range(12):
                        assemble_scaled(reg_s)
                        cb, info = dpbtrf(ab, lower=0, overwrite_ab=1)
                        if info == 0:
                            break
                        reg_s *= 10.0

            def solve_normal(rhs_vec):
                nonlocal lu_fallback, used_splu_fallback
                if info == 0 and not use_scaled:
                    sol, _ = dpbtrs(cb, rhs_vec, lower=0, overwrite_b=0)
                    return sol
                if info == 0 and use_scaled:
                    sol_s, _ = dpbtrs(cb, rhs_vec * inv_sqrt_d, lower=0, overwrite_b=0)
                    sol = sol_s * inv_sqrt_d
                    for _ in range(2):
                        Kx = diag_k * sol
                        if m > 1:
                            Kx[:-1] += sup1_k * sol[1:]
                            Kx[1:] += sup1_k * sol[:-1]
                        if m > 2:
                            Kx[:-2] += sup2_k * sol[2:]
                            Kx[2:] += sup2_k * sol[:-2]
                        dx_s, _ = dpbtrs(
                            cb, (rhs_vec - Kx) * inv_sqrt_d, lower=0, overwrite_b=0
                        )
                        sol = sol + dx_s * inv_sqrt_d
                    return sol
                if lu_fallback is None:
                    sol, lu_fallback = _solve_kkt_splu_fallback(
                        m, alpha_min, alpha_max, w1, w2, rhs_vec, lam=lam
                    )
                    used_splu_fallback = True
                    return sol
                return lu_fallback.solve(rhs_vec)

            # Predictor RHS: -rd - (A1 v1 + A2 v2)
            v1 = w1 * rp1 - y1
            v2 = w2 * rp2 - y2
            np.subtract(v1, v2, out=tmp1)
            _apply_L_into(tmp1, tmp2)
            rhs_buf[:] = -rd - tmp2 - alpha_min * v1 + alpha_max * v2

            try:
                dF_aff = solve_normal(rhs_buf)
            except Exception:
                status = "FactorizationFailed"
                break

            _apply_L_into(dF_aff, LdF)
            ds1_aff = -rp1 - LdF - alpha_min * dF_aff
            ds2_aff = -rp2 + LdF + alpha_max * dF_aff
            dy1_aff = -y1 - w1 * ds1_aff
            dy2_aff = -y2 - w2 * ds2_aff

            a_p_aff = max_step_pair(s1, ds1_aff, s2, ds2_aff)
            a_d_aff = max_step_pair(y1, dy1_aff, y2, dy2_aff)
            mu_aff = (
                float(np.dot(s1 + a_p_aff * ds1_aff, y1 + a_d_aff * dy1_aff))
                + float(np.dot(s2 + a_p_aff * ds2_aff, y2 + a_d_aff * dy2_aff))
            ) / (2.0 * m)
            ratio = mu_aff / max(mu, 1e-30)

            # Adaptive Mehrotra centering with gap-collapse safeguard:
            # keep barrier mu balanced if dual/primal residuals lag behind gap
            sigma = ratio * ratio * ratio
            res_max = max(p_res, d_res)
            if (not is_warm) and res_max > tol and gap < 50.0 * res_max:
                sigma = 0.95 if gap < 2.0 * res_max else min(max(sigma, 0.5), 0.8)
            elif is_warm and res_max > tol and gap < 1e-14:
                sigma = 0.95
            elif p_res < 1e-7 and d_res < 1e-7:
                sigma = min(max(sigma, 1e-10), 0.5)
            elif res_max > 1e-4:
                sigma = min(max(sigma, 1e-2), 0.5)
            else:
                sigma = min(max(sigma, 1e-3), 0.5)

            smu = sigma * mu
            v1 -= (ds1_aff * dy1_aff - smu) / s1
            v2 -= (ds2_aff * dy2_aff - smu) / s2
            np.subtract(v1, v2, out=tmp1)
            _apply_L_into(tmp1, tmp2)
            rhs_buf[:] = -rd - tmp2 - alpha_min * v1 + alpha_max * v2

            try:
                dF = solve_normal(rhs_buf)
            except Exception:
                status = "FactorizationFailed"
                break

            _apply_L_into(dF, LdF)
            ds1 = -rp1 - LdF - alpha_min * dF
            ds2 = -rp2 + LdF + alpha_max * dF
            dy1 = (-s1 * y1 - ds1_aff * dy1_aff + smu - y1 * ds1) / s1
            dy2 = (-s2 * y2 - ds2_aff * dy2_aff + smu - y2 * ds2) / s2

            tau_step = (
                0.999
                if (
                    p_res < 1e-8
                    and d_res < 1e-8
                    and (gap >= 10.0 * res_max if not is_warm else gap >= 1e-14)
                )
                else 0.995
            )
            a_p = min(1.0, tau_step * max_step_pair(s1, ds1, s2, ds2))
            a_d = min(1.0, tau_step * max_step_pair(y1, dy1, y2, dy2))

            F += a_p * dF
            s1 += a_p * ds1
            s2 += a_p * ds2
            y1 += a_d * dy1
            y2 += a_d * dy2

        # Independent final KKT audit for this pass
        _apply_L_into(F, LF)
        A1F = LF + alpha_min * F
        A2F = -(LF + alpha_max * F)
        rp1 = A1F + s1 - b
        rp2 = A2F + s2 + b
        np.subtract(y1, y2, out=tmp1)
        _apply_L_into(tmp1, tmp2)
        rd = LF + c + tmp2 + alpha_min * y1 - alpha_max * y2
        if lam > 0.0:
            _apply_L_into(LF, L2F)
            rd += lam * L2F

        p_res = math.hypot(float(np.linalg.norm(rp1)), float(np.linalg.norm(rp2))) / norm_b
        d_res = float(np.linalg.norm(rd)) / norm_c
        gap = float(np.dot(s1, y1) + np.dot(s2, y2))
        p_viol = max(float(np.max(A1F - b)), float(np.max(A2F + b)), 0.0)
        x_proj = u - _apply_DT(F)
        mass_res = float(abs(np.sum(x_proj) - np.sum(u)))

        kkt_passed = (
            status == "Optimal"
            and np.isfinite(p_res)
            and np.isfinite(d_res)
            and np.isfinite(gap)
            and np.isfinite(p_viol)
            and p_res <= kkt_tol
            and p_viol <= kkt_tol
            and d_res <= kkt_tol
            and gap <= kkt_tol
            and mass_res <= kkt_tol
        )
        return F, x_proj, status, kkt_passed, iters, p_res, p_viol, d_res, gap, mass_res, used_splu_fallback

    # Choose initial iterate with strict interior check for warm starts
    F_mid_cache = None

    def get_F_mid():
        nonlocal F_mid_cache
        if F_mid_cache is None:
            F_mid_cache = _solve_midpoint_flux(m, alpha_min, alpha_max, b)
        return F_mid_cache

    used_warm_start = False
    used_cold_fallback = False

    if F_warm is not None:
        F_cand = np.asarray(F_warm, dtype=np.float64)
        if F_cand.shape == (m,) and np.all(np.isfinite(F_cand)):
            _apply_L_into(F_cand, LF)
            s1_w = b - (LF + alpha_min * F_cand)
            s2_w = -b + (LF + alpha_max * F_cand)
            max_viol_w = max(float(np.max(-s1_w)), float(np.max(-s2_w)), 0.0)
            min_slack_w = min(float(np.min(s1_w)), float(np.min(s2_w)))
            if max_viol_w <= 0.05 * norm_b:
                # Pull boundary-hugging warm starts strictly into the interior
                if min_slack_w < 1e-6 * norm_b:
                    F_mid = get_F_mid()
                    F_init = 0.85 * F_cand + 0.15 * F_mid
                else:
                    F_init = F_cand
                used_warm_start = True
            else:
                F_init = get_F_mid()
        else:
            F_init = get_F_mid()
    else:
        # O(n) warm-start from balanced prefix sum of mass-conserving x_noisy
        x_shift = x_noisy + float(np.mean(r))
        F_raw = prefix_sum_balanced(u - x_shift)
        _apply_L_into(F_raw, LF)
        s1_raw = b - (LF + alpha_min * F_raw)
        s2_raw = -b + (LF + alpha_max * F_raw)
        max_viol_raw = max(float(np.max(-s1_raw)), float(np.max(-s2_raw)), 0.0)
        if max_viol_raw <= 0.05 * norm_b and lam == 0.0:
            F_init = F_raw
            used_warm_start = True
        else:
            F_init = get_F_mid()

    (
        F, x_proj, status, kkt_passed, iters,
        p_res, p_viol, d_res, gap, mass_res, used_splu_fallback,
    ) = run_ipm_pass(F_init, used_warm_start)

    # Automatic cold-start fallback to strict interior F_mid if warm-start fails
    if used_warm_start and (status != "Optimal" or not kkt_passed):
        (
            F_c, x_c, st_c, kp_c, it_c,
            pr_c, pv_c, dr_c, gp_c, mr_c, splu_c,
        ) = run_ipm_pass(get_F_mid(), False)
        used_cold_fallback = True
        iters_total = iters + it_c
        # Accept cold-start result whenever it achieves Optimal or lower KKT residual
        warm_max = max(p_res, p_viol, d_res, gap, mass_res) if math.isfinite(d_res) else math.inf
        cold_max = max(pr_c, pv_c, dr_c, gp_c, mr_c) if math.isfinite(dr_c) else math.inf
        if kp_c or (st_c == "Optimal" and status != "Optimal") or cold_max < warm_max:
            F, x_proj, status, kkt_passed = F_c, x_c, st_c, kp_c
            p_res, p_viol, d_res, gap, mass_res = pr_c, pv_c, dr_c, gp_c, mr_c
            used_splu_fallback = used_splu_fallback or splu_c
        iters = iters_total

    if not kkt_passed:
        if status == "Optimal":
            status = "KKTCheckFailed"
        if strict:
            raise RuntimeError(
                f"v3 Banded QP KKT failed (status={status}, iters={iters}, "
                f"p_res={p_res:.3e}, p_viol={p_viol:.3e}, "
                f"d_res={d_res:.3e}, gap={gap:.3e}, mass_res={mass_res:.3e})"
            )

    a_rec = _flux_to_conductivity(F, x_proj, scale, a_min, a_max)
    dx_val = x_proj[:-1] - x_proj[1:]
    obj_val = 0.5 * float(np.sum((x_proj - x_noisy) ** 2))
    if lam > 0.0:
        obj_val += 0.5 * lam * float(np.dot(dx_val, dx_val))

    diag = {
        "status": status,
        "kkt_passed": bool(kkt_passed),
        "iters": int(iters),
        "primal_res": float(p_res),
        "primal_viol": float(p_viol),
        "dual_res": float(d_res),
        "duality_gap": float(gap),
        "mass_res": float(mass_res),
        "obj_val": float(obj_val),
        "lam": float(lam),
        "used_warm_start": bool(used_warm_start),
        "used_cold_fallback": bool(used_cold_fallback),
        "used_splu_fallback": bool(used_splu_fallback),
    }
    if return_flux:
        return a_rec, x_proj, diag, F
    return a_rec, x_proj, diag


# ---------------------------------------------------------------------------
# 1D Noise-Robust Recovery: Tikhonov & Morozov Discrepancy Principle
# ---------------------------------------------------------------------------

def solve_tikhonov_1d(u, x_noisy, lam):
    """Solve min_{1^T x = 1^T u} 0.5*||x - x_noisy||^2 + 0.5*lam*||Dx||^2."""
    u = np.asarray(u, dtype=np.float64)
    x_noisy = np.asarray(x_noisy, dtype=np.float64)
    n = len(u)
    x_shift = x_noisy + float(np.mean(u - x_noisy))
    if lam <= 0.0:
        return x_shift
    B = np.zeros((3, n), dtype=np.float64)
    B[0, 1:] = -lam
    B[2, :-1] = -lam
    B[1, :] = 1.0 + 2.0 * lam
    B[1, 0] = 1.0 + lam
    B[1, -1] = 1.0 + lam
    return solve_banded((1, 1), B, x_shift, overwrite_ab=True, check_finite=False)


def recover_conductivity_tikhonov_morozov(
    u, x_noisy, delta_noise, T=T_DEFAULT, tau=1.02, a_min=MIN_A, a_max=MAX_A
):
    """Unconstrained H^1 Tikhonov regularization with Morozov discrepancy principle."""
    u = np.asarray(u, dtype=np.float64)
    x_noisy = np.asarray(x_noisy, dtype=np.float64)
    n = len(u)
    target = float(tau) * float(delta_noise)
    x0 = solve_tikhonov_1d(u, x_noisy, 0.0)
    if float(np.linalg.norm(x0 - x_noisy)) >= target:
        x_rec, lam_star = x0, 0.0
    else:
        lo, hi = -10.0, 12.0
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            xm = solve_tikhonov_1d(u, x_noisy, 10.0 ** mid)
            if float(np.linalg.norm(xm - x_noisy)) < target:
                lo = mid
            else:
                hi = mid
        lam_star = 10.0 ** (0.5 * (lo + hi))
        x_rec = solve_tikhonov_1d(u, x_noisy, lam_star)

    F_rec = prefix_sum_balanced(u - x_rec)
    a_rec = _flux_to_conductivity(F_rec, x_rec, T * n * n, a_min, a_max)
    diag = {
        "lam_star": float(lam_star),
        "residual_norm": float(np.linalg.norm(x_rec - x_noisy)),
        "target_norm": float(target),
    }
    return a_rec, x_rec, diag


def recover_conductivity_qp_morozov(
    u,
    x_noisy,
    delta_noise,
    T=T_DEFAULT,
    tau=1.00,
    a_min=MIN_A,
    a_max=MAX_A,
    n_bisect=12,
):
    """
    Monotone flux cone QP with H^1 Tikhonov regularization selected via
    Morozov's discrepancy principle: ||x(lam) - x_noisy||_2 = tau * delta_noise.

    Uses safe log-bisection over lam: only warm-starts when consecutive
    log10(lam) values are close (|d log10(lam)| <= 0.5) and the prior solve
    reached Optimal, relying on strict interior cold starts across large
    order-of-magnitude jumps (with automatic cold-start fallback inside v3).
    """
    target = float(tau) * float(delta_noise)
    a0, x0, d0, F0 = recover_conductivity_qp_banded_v3(
        u, x_noisy, T=T, a_min=a_min, a_max=a_max, lam=0.0,
        tol=1e-11, kkt_tol=1e-11, strict=False, return_flux=True,
    )
    r0 = float(np.linalg.norm(x0 - x_noisy))
    r0_over_delta = r0 / max(float(delta_noise), 1e-30)

    if r0 >= target:
        d0["lam_star"] = 0.0
        d0["residual_norm"] = r0
        d0["r0_over_delta"] = r0_over_delta
        d0["bisect_evals"] = 1
        return a0, x0, d0

    lo, hi = -6.0, 7.0
    prev_log_lam = None
    F_w = None
    evals = 1
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        warm_arg = (
            F_w
            if (F_w is not None and prev_log_lam is not None and abs(mid - prev_log_lam) <= 0.5)
            else None
        )
        _, xm, dm, Fm = recover_conductivity_qp_banded_v3(
            u, x_noisy, T=T, a_min=a_min, a_max=a_max, lam=10.0 ** mid,
            F_warm=warm_arg, tol=1e-9, kkt_tol=1e-8, strict=False, return_flux=True,
        )
        evals += 1
        if dm["status"] == "Optimal" and dm["kkt_passed"]:
            F_w = Fm
            prev_log_lam = mid
        else:
            F_w = None
            prev_log_lam = None
        if float(np.linalg.norm(xm - x_noisy)) < target:
            lo = mid
        else:
            hi = mid

    log_lam_star = 0.5 * (lo + hi)
    lam_star = 10.0 ** log_lam_star
    warm_final = (
        F_w
        if (F_w is not None and prev_log_lam is not None and abs(log_lam_star - prev_log_lam) <= 0.5)
        else None
    )
    a_rec, x_rec, diag = recover_conductivity_qp_banded_v3(
        u, x_noisy, T=T, a_min=a_min, a_max=a_max, lam=lam_star,
        F_warm=warm_final, tol=1e-11, kkt_tol=1e-11, strict=False,
    )
    evals += 1
    diag["lam_star"] = float(lam_star)
    diag["residual_norm"] = float(np.linalg.norm(x_rec - x_noisy))
    diag["r0_over_delta"] = float(r0_over_delta)
    diag["bisect_evals"] = int(evals)
    return a_rec, x_rec, diag


# ---------------------------------------------------------------------------
# 1D Contour Evaluators
# ---------------------------------------------------------------------------

def local_heat_exact_eigh(a, u, T=T_DEFAULT):
    """Exact evaluator for u^T exp(-M(a)) u via tridiagonal eigendecomposition."""
    a = np.asarray(a, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    n = len(a) + 1
    c = a * (T * n * n)
    d = np.r_[0.0, c] + np.r_[c, 0.0]
    e = -c
    w, V = eigh_tridiagonal(d, e)
    w = np.maximum(w, 0.0)
    proj = V.T @ u
    return float(np.sum((proj ** 2) * np.exp(-w)))


def local_heat_parabolic_79(a, u, T=T_DEFAULT):
    """79-point parabolic contour baseline."""
    M = build_1d_tridiag(a, T=T)
    v = 1.0 + 1j * np.arange(79) / 12.0
    z = v * v
    wt = np.exp(z) / (12.0 * math.pi * v)
    wt[1:] *= 2.0
    total = 0.0
    for zk, wk in zip(z, wt):
        sol = solve_1d_shifted(M, zk * u, zk)
        total += float(np.real(wk * np.dot(u, sol)))
    return total, 79


def _talbot_nodes(n_poles):
    """Validate even n_poles in [4, 20] and return Weideman (2006) nodes."""
    if isinstance(n_poles, bool) or not isinstance(n_poles, (int, np.integer)):
        raise ValueError(f"n_poles must be an integer, got {type(n_poles).__name__}.")
    N = int(n_poles)
    if N % 2 != 0:
        raise ValueError(
            f"n_poles must be even for conjugate-symmetric Talbot quadrature, got {N}."
        )
    if N < 4 or N > 20:
        raise ValueError(
            f"n_poles must satisfy 4 <= n_poles <= 20 to avoid binary64 exponential "
            f"cancellation in exp(z_k), got {N}."
        )
    half = N // 2
    theta = (np.arange(half) + 0.5) * (math.pi / half)
    cot_term = 1.0 / np.tan(0.6407 * theta)
    z = N * (-0.6122 + 0.5017 * theta * cot_term + 0.2645j * theta)
    dz = N * (
        0.5017 * cot_term
        - 0.5017 * 0.6407 * theta * (1.0 + cot_term ** 2)
        + 0.2645j
    )
    return z, dz, half


def local_heat_talbot_fewpole(a, u, n_poles=16, T=T_DEFAULT):
    """Weideman (2006) optimized cotangent Talbot contour for u^T exp(-M) u."""
    z, dz, half = _talbot_nodes(n_poles)
    M = build_1d_tridiag(a, T=T)
    dtheta = math.pi / half
    total = 0.0
    for zk, dzk in zip(z, dz):
        sol = solve_1d_shifted(M, u, zk)
        val = np.exp(zk) * np.dot(u, sol) * dzk
        total += float(np.imag(val)) * (dtheta / math.pi)
    return total, half


# ---------------------------------------------------------------------------
# 2D Separable Spatial Heat Recovery Prototype
# ---------------------------------------------------------------------------

def _build_1d_sparse_M(a, T=T_DEFAULT):
    n = len(a) + 1
    c = np.asarray(a, dtype=np.float64) * (T * n * n)
    d = np.r_[0.0, c] + np.r_[c, 0.0]
    return sp.diags([-c, d, -c], [-1, 0, 1], shape=(n, n), format="csc")


def build_2d_sparse_M(ax, ay, T=T_DEFAULT):
    """Build 2D separable sparse operator M_2D = I_ny kron M_x + M_y kron I_nx."""
    nx = len(ax) + 1
    ny = len(ay) + 1
    Mx = _build_1d_sparse_M(ax, T=T)
    My = _build_1d_sparse_M(ay, T=T)
    return (
        sp.kron(sp.eye(ny, format="csc"), Mx, format="csc")
        + sp.kron(My, sp.eye(nx, format="csc"), format="csc")
    )


def build_2d_general_sparse_M(Ax_faces, Ay_faces, T=T_DEFAULT):
    """
    Build general (potentially non-separable) 2D 5-point finite-volume
    Neumann diffusion operator on an nx x ny grid.
      - Ax_faces: shape (nx - 1, ny), x-face conductivities
      - Ay_faces: shape (nx, ny - 1), y-face conductivities
    Ordering matches U.ravel(order='F') (column-major: idx = i + j * nx).
    """
    nx = Ax_faces.shape[0] + 1
    ny = Ay_faces.shape[1] + 1
    N = nx * ny
    cx = Ax_faces * (T * nx * nx)
    cy = Ay_faces * (T * ny * ny)

    rows, cols, vals = [], [], []
    diag = np.zeros(N, dtype=np.float64)

    # x-face couplings: (i, j) <-> (i+1, j)
    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny), indexing="ij")
    u_idx = (ii + jj * nx).ravel()
    v_idx = ((ii + 1) + jj * nx).ravel()
    w_x = cx.ravel()
    rows.extend([u_idx, v_idx])
    cols.extend([v_idx, u_idx])
    vals.extend([-w_x, -w_x])
    np.add.at(diag, u_idx, w_x)
    np.add.at(diag, v_idx, w_x)

    # y-face couplings: (i, j) <-> (i, j+1)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny - 1), indexing="ij")
    u_idx = (ii + jj * nx).ravel()
    v_idx = (ii + (jj + 1) * nx).ravel()
    w_y = cy.ravel()
    rows.extend([u_idx, v_idx])
    cols.extend([v_idx, u_idx])
    vals.extend([-w_y, -w_y])
    np.add.at(diag, u_idx, w_y)
    np.add.at(diag, v_idx, w_y)

    idx_all = np.arange(N)
    rows.append(idx_all)
    cols.append(idx_all)
    vals.append(diag)
    return sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )


def solve_2d_resolvent_kronecker(ax, ay, U, T=T_DEFAULT):
    """Exact 2D resolvent X = (I + M_2D(ax, ay))^{-1} U via Kronecker eigh."""
    nx, ny = U.shape
    cx = np.asarray(ax, dtype=np.float64) * (T * nx * nx)
    dx = np.r_[0.0, cx] + np.r_[cx, 0.0]
    cy = np.asarray(ay, dtype=np.float64) * (T * ny * ny)
    dy = np.r_[0.0, cy] + np.r_[cy, 0.0]
    wx, Vx = eigh_tridiagonal(dx, -cx)
    wy, Vy = eigh_tridiagonal(dy, -cy)
    U_hat = Vx.T @ U @ Vy
    X_hat = U_hat / (1.0 + wx[:, None] + wy[None, :])
    return Vx @ X_hat @ Vy.T


def local_heat_2d_exact(ax, ay, U, T=T_DEFAULT):
    """Exact 2D heat response <U, exp(-M_2D) U> via Kronecker 1D eigh."""
    nx, ny = U.shape
    cx = np.asarray(ax, dtype=np.float64) * (T * nx * nx)
    dx = np.r_[0.0, cx] + np.r_[cx, 0.0]
    cy = np.asarray(ay, dtype=np.float64) * (T * ny * ny)
    dy = np.r_[0.0, cy] + np.r_[cy, 0.0]
    wx, Vx = eigh_tridiagonal(dx, -cx)
    wy, Vy = eigh_tridiagonal(dy, -cy)
    wx = np.maximum(wx, 0.0)
    wy = np.maximum(wy, 0.0)
    U_hat = Vx.T @ U @ Vy
    W = wx[:, None] + wy[None, :]
    return float(np.sum((U_hat ** 2) * np.exp(-W)))


def local_heat_2d_nonseparable_expm(M_2d_sparse, U):
    """Exact reference for general non-separable 2D M via expm_multiply."""
    u_vec = U.ravel(order="F")
    exp_u = spla.expm_multiply(-M_2d_sparse, u_vec)
    return float(np.dot(u_vec, exp_u))


def local_heat_2d_kronecker_talbot(ax, ay, U, n_poles=16, T=T_DEFAULT):
    """
    2D Kronecker Talbot-16 contour evaluator for separable M_2D = I x Mx + My x I:
    1D eigendecomposition along y (O(ny^2)) followed by a single vectorized
    batched complex Thomas tridiagonal solve across all (half * ny) systems.
    """
    z, dz, half = _talbot_nodes(n_poles)
    nx, ny = U.shape
    cy = np.asarray(ay, dtype=np.float64) * (T * ny * ny)
    dy = np.r_[0.0, cy] + np.r_[cy, 0.0]
    wy, Vy = eigh_tridiagonal(dy, -cy)
    U_y = U @ Vy  # (nx, ny)

    cx = np.asarray(ax, dtype=np.float64) * (T * nx * nx)
    dx = np.r_[0.0, cx] + np.r_[cx, 0.0]
    off = -cx  # length nx - 1

    shifts = (z[:, None] + wy[None, :]).ravel()  # length B = half * ny
    B = len(shifts)
    rhs = np.tile(U_y, (1, half)).astype(np.complex128)

    c_prime = np.empty((nx - 1, B), dtype=np.complex128)
    d_prime = np.empty((nx, B), dtype=np.complex128)
    denom = dx[0] + shifts
    c_prime[0] = off[0] / denom
    d_prime[0] = rhs[0] / denom
    for i in range(1, nx - 1):
        oi_prev = off[i - 1]
        denom = (dx[i] + shifts) - oi_prev * c_prime[i - 1]
        c_prime[i] = off[i] / denom
        d_prime[i] = (rhs[i] - oi_prev * d_prime[i - 1]) / denom
    oi_last = off[nx - 2]
    denom = (dx[nx - 1] + shifts) - oi_last * c_prime[nx - 2]
    d_prime[nx - 1] = (rhs[nx - 1] - oi_last * d_prime[nx - 2]) / denom

    sol = np.empty((nx, B), dtype=np.complex128)
    sol[nx - 1] = d_prime[nx - 1]
    for i in range(nx - 2, -1, -1):
        sol[i] = d_prime[i] - c_prime[i] * sol[i + 1]

    sol_3d = sol.reshape(nx, half, ny)
    quad_k = np.einsum("ij,ikj->k", U_y, sol_3d)
    dtheta = math.pi / half
    total = float(np.sum(np.imag(np.exp(z) * quad_k * dz)) * (dtheta / math.pi))
    return total, half


def local_heat_2d_sparse_talbot(ax, ay, U, n_poles=16, T=T_DEFAULT):
    """2D sparse direct (`spsolve`) Talbot contour baseline."""
    z, dz, half = _talbot_nodes(n_poles)
    M2 = build_2d_sparse_M(ax, ay, T=T)
    I2 = sp.eye(M2.shape[0], format="csc")
    u_vec = U.ravel(order="F")
    dtheta = math.pi / half
    total = 0.0
    for zk, dzk in zip(z, dz):
        sol = spla.spsolve(M2 + zk * I2, u_vec)
        total += float(np.imag(np.exp(zk) * np.dot(u_vec, sol) * dzk)) * (dtheta / math.pi)
    return total, half


def local_heat_2d_sparse_p79(ax, ay, U, T=T_DEFAULT):
    """2D sparse direct (`spsolve`) 79-point parabolic contour baseline."""
    M2 = build_2d_sparse_M(ax, ay, T=T)
    I2 = sp.eye(M2.shape[0], format="csc")
    u_vec = U.ravel(order="F")
    v = 1.0 + 1j * np.arange(79) / 12.0
    z = v * v
    wt = np.exp(z) / (12.0 * math.pi * v)
    wt[1:] *= 2.0
    total = 0.0
    for zk, wk in zip(z, wt):
        sol = spla.spsolve(M2 + zk * I2, zk * u_vec)
        total += float(np.real(wk * np.dot(u_vec, sol)))
    return total, 79


def recover_2d_separable_one(U, X_noisy, T=T_DEFAULT, a_min=MIN_A, a_max=MAX_A):
    """Unprojected 2D marginal recovery baseline."""
    ux = U.mean(axis=1)
    xx = X_noisy.mean(axis=1)
    uy = U.mean(axis=0)
    xy = X_noisy.mean(axis=0)
    ax_one, _ = recover_conductivity_one(ux, xx, T=T, a_min=a_min, a_max=a_max)
    ay_one, _ = recover_conductivity_one(uy, xy, T=T, a_min=a_min, a_max=a_max)
    return ax_one, ay_one, {"status": "Unprojected2DBaseline"}


def recover_2d_separable_ad_ipm(
    U, X_noisy, T=T_DEFAULT, a_min=MIN_A, a_max=MAX_A, strict=True
):
    """
    2D Alternating-Direction / Marginal Monotone Flux Cone Recovery:
    Because M_y 1 = 0 and 1^T M_x = 0 (Neumann mass conservation), row and
    column marginals satisfy exact decoupled 1D resolvent equations:
        (I + M_x(ax)) x_bar_x = u_bar_x,
        (I + M_y(ay)) x_bar_y = u_bar_y.
    Recovers (ax, ay) via two O(nx) / O(ny) Banded IPM v3 solves.

    Note: Identifiability requires non-zero row/column marginals u_bar_x, u_bar_y.
    For zero-marginal sources (e.g., antisymmetric dipole/quadrupole U), a
    UserWarning is emitted and `diag["marginal_identifiable"]` is set to False.
    """
    ux = U.mean(axis=1)
    xx = X_noisy.mean(axis=1)
    uy = U.mean(axis=0)
    xy = X_noisy.mean(axis=0)

    norm_U = max(float(np.linalg.norm(U)), 1e-30)
    norm_ux = float(np.linalg.norm(ux))
    norm_uy = float(np.linalg.norm(uy))
    marginal_identifiable = (
        norm_ux > 1e-12 * norm_U and norm_uy > 1e-12 * norm_U
    )
    if not marginal_identifiable:
        warnings.warn(
            f"2D marginal decoupling has near-zero source marginals "
            f"(||u_x||={norm_ux:.3e}, ||u_y||={norm_uy:.3e}, ||U||={norm_U:.3e}); "
            f"conductivities (ax, ay) are not identifiable from 1D marginals alone.",
            UserWarning,
            stacklevel=2,
        )

    ax_rec, xx_proj, diag_x = recover_conductivity_qp_banded_v3(
        ux, xx, T=T, a_min=a_min, a_max=a_max, strict=strict
    )
    ay_rec, xy_proj, diag_y = recover_conductivity_qp_banded_v3(
        uy, xy, T=T, a_min=a_min, a_max=a_max, strict=strict
    )
    diag = {
        "kkt_passed": bool(diag_x["kkt_passed"] and diag_y["kkt_passed"]),
        "marginal_identifiable": bool(marginal_identifiable),
        "norm_ux": float(norm_ux),
        "norm_uy": float(norm_uy),
        "iters_x": diag_x["iters"],
        "iters_y": diag_y["iters"],
        "max_kkt_res": float(max(
            diag_x["primal_res"],
            diag_x["primal_viol"],
            diag_x["dual_res"],
            diag_x["duality_gap"],
            diag_x["mass_res"],
            diag_y["primal_res"],
            diag_y["primal_viol"],
            diag_y["dual_res"],
            diag_y["duality_gap"],
            diag_y["mass_res"],
        )),
    }
    return ax_rec, ay_rec, diag


# ---------------------------------------------------------------------------
# Synthetic Test Field & Noise Generators
# ---------------------------------------------------------------------------

def make_noise_vector(n, mode, rng):
    """Unit-norm spatial noise generators: checkerboard, gaussian, lowfreq."""
    if mode == "checkerboard":
        r = np.ones(n, dtype=np.float64)
        r[::2] = -1.0
    elif mode == "gaussian":
        r = rng.standard_normal(n)
    elif mode == "lowfreq":
        grid = np.linspace(0.0, 1.0, n)
        r = np.sin(2.0 * math.pi * grid) + 0.5 * np.cos(4.0 * math.pi * grid)
    else:
        raise ValueError(f"Unknown noise mode: {mode}")
    return r / np.linalg.norm(r)


def make_conductivity_field(n, field_type):
    """Generate 1D conductivity fields on n-1 faces in [MIN_A, MAX_A]."""
    x_grid = np.linspace(0.0, 1.0, n - 1)
    if field_type == "smooth":
        a = (
            1.2
            + 0.9 * np.sin(3.0 * math.pi * x_grid)
            + 0.4 * np.cos(7.0 * math.pi * x_grid)
        )
        return np.clip(a, MIN_A, MAX_A)
    if field_type == "step":
        return np.where(x_grid < 0.5, MIN_A, MAX_A).astype(np.float64)
    raise ValueError(f"Unknown field_type: {field_type}")
