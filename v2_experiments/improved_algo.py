"""
05_spatial-heat-recovery (v2): 1D Spatial Heat Recovery via Banded Primal-Dual
Interior-Point QP Projection and Even-Order Talbot Contour Integration.

Scope and Limitations:
  - This module is strictly a 1D finite-volume fast inversion and forward
    heat-response solver on n cells (m = n - 1 interior faces) with Neumann
    boundary conditions.
  - 2D/3D Generalization Limitation: In 1D, the discrete divergence operator
    D^T has a trivial nullspace on R^{n-1}, so the face flux F satisfying
    D^T F = u - x is uniquely determined by cumulative sums and the convex
    monotone-flux-cone QP normal equations reduce to an O(n) symmetric positive
    definite pentadiagonal system. In 2D/3D, ker(div) is high-dimensional
    (divergence-free circulating / curl modes), so face fluxes are not uniquely
    determined by u - x and the KKT system no longer has constant narrow
    bandwidth; sparse direct factorization incurs O(N^{3/2}) fill-in in 2D.

Implemented Algorithms:
  1. `recover_conductivity_qp_banded`: Exact convex QP projection onto the 1D
     monotone flux cone using a Mehrotra predictor-corrector Banded Primal-Dual
     IPM (`scipy.linalg.cholesky_banded` on the pentadiagonal normal equations,
     with sparse `splu` fallback and strict KKT residual / status verification).
  2. `recover_conductivity_one`: Unprojected single-pass face-flux division
     baseline (`one`) for ablation comparison.
  3. `local_heat_talbot_fewpole`: Weideman (2006) optimized cotangent Talbot
     contour for u^T exp(-M) u, strictly enforcing even n_poles in [4, 20]
     (default n_poles=16, i.e., 8 complex tridiagonal solves) to prevent
     binary64 exponential cancellation.
  4. `local_heat_parabolic_79`: Original 79-point parabolic contour baseline.
  5. `local_heat_exact_eigh`: Exact reference via `scipy.linalg.eigh_tridiagonal`.
"""
import math
import numpy as np
from scipy.linalg import (
    cholesky_banded,
    cho_solve_banded,
    eigh_tridiagonal,
    solve_banded,
)
import scipy.sparse as sp
import scipy.sparse.linalg as spla

T_DEFAULT = 0.08
MIN_A = 0.3
MAX_A = 3.0


def build_1d_tridiag(edges, T=T_DEFAULT):
    """Build banded 1D finite-volume diffusion operator M = T * n^2 * D^T diag(a) D."""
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


def _apply_DT(F):
    """Apply transpose of forward difference D^T to flux vector F of length n-1."""
    n = len(F) + 1
    out = np.empty(n, dtype=np.float64)
    out[0] = F[0]
    if n > 2:
        out[1:-1] = F[1:] - F[:-1]
    out[-1] = -F[-1]
    return out


def _solve_kkt_splu_fallback(m, alpha_min, alpha_max, w1, w2, rhs):
    """Sparse LU fallback for the SPD normal equations K dF = rhs."""
    diags_L = [-np.ones(m - 1), np.full(m, 2.0), -np.ones(m - 1)]
    L = sp.diags(diags_L, [-1, 0, 1], shape=(m, m), format="csc")
    I_m = sp.eye(m, format="csc")
    A1 = L + alpha_min * I_m
    A2 = -(L + alpha_max * I_m)
    K = L + A1 @ sp.diags(w1, 0, format="csc") @ A1 + A2 @ sp.diags(w2, 0, format="csc") @ A2
    lu = spla.splu(K.tocsc())
    return lu.solve(rhs), lu


def recover_conductivity_one(u, x_noisy, T=T_DEFAULT, a_min=MIN_A, a_max=MAX_A):
    """
    Unprojected single-pass baseline (`one`):
    Shifts x_noisy for mass conservation, computes face fluxes via balanced
    prefix sums, divides by -diff(x) * T * n^2, and clips to [a_min, a_max].
    """
    u = np.asarray(u, dtype=np.float64)
    x_noisy = np.asarray(x_noisy, dtype=np.float64)
    n = len(u)
    x_shift = x_noisy + float(np.mean(u - x_noisy))
    F_raw = prefix_sum_balanced(u - x_shift)
    dx_raw = x_shift[:-1] - x_shift[1:]
    denom = dx_raw * (T * n * n)
    a_est = np.where(np.abs(denom) > 1e-18, F_raw / denom, 0.5 * (a_min + a_max))
    a_est = np.clip(a_est, a_min, a_max)
    return a_est, {"status": "UnprojectedBaseline"}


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
    """
    Exact convex QP projection onto the 1D monotone flux cone via a Mehrotra
    predictor-corrector Banded Primal-Dual Interior-Point Method:

        min_{F in R^{n-1}}  0.5 * || (u - D^T F) - x_noisy ||_2^2
        s.t.  (L + alpha_min I) F <= D u,
             -(L + alpha_max I) F <= -D u,

    where L = D D^T is tridiagonal, alpha_min = 1 / (T * n^2 * a_max),
    alpha_max = 1 / (T * n^2 * a_min), and x = u - D^T F satisfies exact mass
    conservation 1^T x = 1^T u.

    Each IPM iteration solves the SPD pentadiagonal normal equations
    K = L + A_1 W_1 A_1 + A_2 W_2 A_2 in O(n) via `scipy.linalg.cholesky_banded`
    (with sparse `splu` fallback). Strictly verifies solver status and KKT
    residuals (primal_res, primal_viol, dual_res, duality_gap, mass_res <= kkt_tol).
    """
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

    # Strictly feasible interior initialization: (L + alpha_mid I) F = b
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

        # Assemble SPD pentadiagonal normal equations K = L + A1 W1 A1 + A2 W2 A2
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

    # Final independent KKT audit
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
                f"Banded QP KKT verification failed (status={status}, iters={iters}, "
                f"primal_res={p_res:.3e}, primal_viol={p_viol:.3e}, "
                f"dual_res={d_res:.3e}, duality_gap={gap:.3e}, mass_res={mass_res:.3e})"
            )

    dx = x_proj[:-1] - x_proj[1:]
    denom = dx * scale
    a_rec = np.where(np.abs(denom) > 1e-18, F / denom, 0.5 * (a_min + a_max))
    a_rec = np.clip(a_rec, a_min, a_max)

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
        "rel_duality_gap": float(gap / max(0.5 * float(np.sum((x_proj - x_noisy) ** 2)), 1e-30)),
        "used_splu_fallback": bool(used_splu_fallback),
    }
    return a_rec, x_proj, diag


def local_heat_exact_eigh(a, u, T=T_DEFAULT):
    """
    Exact ground-truth evaluator for u^T exp(-M(a)) u via symmetric tridiagonal
    eigendecomposition (`scipy.linalg.eigh_tridiagonal`).
    """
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
    """Original repository baseline: fixed 79-point parabolic contour."""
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


def local_heat_talbot_fewpole(a, u, n_poles=16, T=T_DEFAULT):
    """
    Weideman (2006) optimized cotangent Talbot contour for u^T exp(-M) u.

    Uses conjugate symmetry z(-theta) = conj(z(theta)), requiring only
    n_poles // 2 complex tridiagonal solves. Strictly requires n_poles to be
    an even integer in [4, 20] (default 16 -> 8 complex solves, ~1e-11 accuracy):
      - Odd n_poles breaks the symmetric midpoint rule on (0, pi).
      - n_poles > 20 triggers binary64 exponential cancellation in exp(z_k).
    """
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

    M = build_1d_tridiag(a, T=T)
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
    return total, half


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
