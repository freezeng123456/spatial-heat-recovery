"""
Project 05 (spatial-heat-recovery) v6.1 Core Algorithms.

Implements:
1. 1D Iterative Regularized Gauss-Newton (IRGNM) + Huber-TV with 4th-order
   difference MAD noise estimation, Morozov stopping, and post-processing
   Bregman debiasing (`solve_1d_adjoint_bregman_tv`).
2. 2D exact-interface P0 weak-form + isotropic TV-ADMM warm start followed by
   3-5 steps of 2D adjoint OLS Gauss-Newton + isotropic Huber-TV refinement
   (`solve_2d_weak_p0_tv_admm`).

Dependencies: Python 3.9+, NumPy, SciPy only.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cho_solve_banded, cholesky_banded
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu


# =============================================================================
# 1. Noise Estimation (4th-Order Difference MAD)
# =============================================================================

_MAD_NORM = 0.6744897501960817
_D4_NORM = np.sqrt(70.0)  # ||[1, -4, 6, -4, 1]||_2 = sqrt(70)


def estimate_noise_mad4_1d(u: np.ndarray) -> float:
    """Estimate additive Gaussian noise std using 4th-order finite-difference MAD."""
    u = np.asarray(u, dtype=np.float64).ravel()
    if u.size < 5:
        return 0.0
    d4 = u[:-4] - 4.0 * u[1:-3] + 6.0 * u[2:-2] - 4.0 * u[3:-1] + u[4:]
    med = np.median(d4)
    mad = np.median(np.abs(d4 - med))
    return float(mad / (_MAD_NORM * _D4_NORM))


def estimate_noise_mad4_2d(u: np.ndarray) -> float:
    """Estimate 2D additive Gaussian noise std via 4th-order directional MAD."""
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or min(u.shape) < 5:
        return 0.0
    d4_x = (
        u[:, :-4]
        - 4.0 * u[:, 1:-3]
        + 6.0 * u[:, 2:-2]
        - 4.0 * u[:, 3:-1]
        + u[:, 4:]
    )
    d4_y = (
        u[:-4, :]
        - 4.0 * u[1:-3, :]
        + 6.0 * u[2:-2, :]
        - 4.0 * u[3:-1, :]
        + u[4:, :]
    )
    d4 = np.concatenate([d4_x.ravel(), d4_y.ravel()])
    med = np.median(d4)
    mad = np.median(np.abs(d4 - med))
    return float(mad / (_MAD_NORM * _D4_NORM))


# =============================================================================
# 2. 1D Cell-Centered FVM Forward Solver & Exact Adjoint / Jacobian
# =============================================================================

def _assemble_1d_fvm_banded(
    a: np.ndarray,
    f: np.ndarray,
    u_left: float,
    u_right: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble SPD tridiagonal FVM matrix (upper banded) and RHS for 1D heat PDE."""
    a = np.asarray(a, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    n = a.size
    h = 1.0 / n
    inv_h2 = 1.0 / (h * h)

    a_face = 2.0 * a[:-1] * a[1:] / (a[:-1] + a[1:])
    t_face = a_face * inv_h2
    t_left = 2.0 * a[0] * inv_h2
    t_right = 2.0 * a[-1] * inv_h2

    diag = np.empty(n, dtype=np.float64)
    diag[0] = t_left + t_face[0]
    diag[1:-1] = t_face[:-1] + t_face[1:]
    diag[-1] = t_face[-1] + t_right

    ab = np.zeros((2, n), dtype=np.float64)
    ab[0, 1:] = -t_face
    ab[1, :] = diag

    rhs = f.copy()
    rhs[0] += t_left * u_left
    rhs[-1] += t_right * u_right
    return ab, rhs


def forward_1d_fvm(
    a: np.ndarray,
    f: np.ndarray,
    u_left: float = 0.0,
    u_right: float = 0.0,
) -> np.ndarray:
    """Solve 1D elliptic PDE -(a u')' = f with cell-centered FVM."""
    ab, rhs = _assemble_1d_fvm_banded(a, f, u_left, u_right)
    cb = cholesky_banded(ab, lower=False)
    return cho_solve_banded((cb, False), rhs)


def forward_and_jacobian_1d_fvm(
    a: np.ndarray,
    f: np.ndarray,
    u_left: float = 0.0,
    u_right: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 1D FVM state u = F(a) and exact Jacobian J(a) = du/da."""
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    h = 1.0 / n
    inv_h2 = 1.0 / (h * h)

    ab, rhs = _assemble_1d_fvm_banded(a, f, u_left, u_right)
    cb = cholesky_banded(ab, lower=False)
    u = cho_solve_banded((cb, False), rhs)

    denom = (a[:-1] + a[1:]) ** 2
    da_left = 2.0 * (a[1:] ** 2) / denom
    da_right = 2.0 * (a[:-1] ** 2) / denom
    du = (u[:-1] - u[1:]) * inv_h2

    g_mat = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n - 1)
    g_mat[idx, idx] -= da_left * du
    g_mat[idx + 1, idx] += da_left * du
    g_mat[idx, idx + 1] -= da_right * du
    g_mat[idx + 1, idx + 1] += da_right * du

    g_mat[0, 0] -= 2.0 * inv_h2 * (u[0] - u_left)
    g_mat[n - 1, n - 1] -= 2.0 * inv_h2 * (u[n - 1] - u_right)

    jac = cho_solve_banded((cb, False), g_mat)
    return u, jac


def _huber_tv_1d(a: np.ndarray, mu: float) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate 1D Huber-TV value, IRLS weights, and D^T W D matrix."""
    da = np.diff(a)
    abs_da = np.abs(da)
    quad = abs_da <= mu
    val = float(np.sum(np.where(quad, 0.5 * da * da / mu, abs_da - 0.5 * mu)))
    w = 1.0 / np.maximum(abs_da, mu)

    n = a.size
    L = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n - 1)
    L[idx, idx] += w
    L[idx + 1, idx + 1] += w
    L[idx, idx + 1] -= w
    L[idx + 1, idx] -= w
    return val, w, L


def solve_1d_adjoint_bregman_tv(
    u_obs: np.ndarray,
    f: np.ndarray,
    u_left: float = 0.0,
    u_right: float = 0.0,
    a_init: Optional[np.ndarray] = None,
    a_min: float = 0.05,
    a_max: float = 20.0,
    q: float = 0.6,
    tau: float = 1.10,
    mu: Optional[float] = None,
    max_outer: int = 35,
    gn_steps: int = 3,
    irls_steps: int = 6,
    bregman_rounds: int = 2,
    sigma_hat: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """1D IRGNM + Huber-TV with Morozov stopping and post-processing Bregman debiasing."""
    u_obs = np.asarray(u_obs, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    n = u_obs.size
    sqrt_n = np.sqrt(float(n))

    if sigma_hat is None:
        sigma_hat = estimate_noise_mad4_1d(u_obs)
    sigma_hat = float(max(sigma_hat, 0.0))

    if a_init is None:
        x_centers = (np.arange(n, dtype=np.float64) + 0.5) / n
        u_harm = u_left * (1.0 - x_centers) + u_right * x_centers
        u_unit = forward_1d_fvm(np.ones(n), f, u_left, u_right) - u_harm
        denom = float(np.dot(u_unit, u_obs - u_harm))
        if denom > 1e-12:
            c0 = float(np.dot(u_unit, u_unit) / denom)
        else:
            c0 = 1.5
        c0 = float(np.clip(c0, max(a_min * 2.0, 0.2), min(a_max * 0.5, 10.0)))
        a = np.full(n, c0, dtype=np.float64)
    else:
        a = np.clip(np.asarray(a_init, dtype=np.float64).copy(), a_min, a_max)
        c0 = float(np.median(a))

    if mu is None:
        mu = 0.004 * max(c0, 0.5)

    eye_n = np.eye(n, dtype=np.float64)
    u_cur, J_cur = forward_and_jacobian_1d_fvm(a, f, u_left, u_right)
    r_cur = u_cur - u_obs
    g0_norm = float(np.linalg.norm(J_cur.T @ r_cur, ord=np.inf))
    lam_0 = max(20.0 * g0_norm, 1e-10)
    lam_min = max(1e-11 * lam_0, 1e-16)
    morozov_tol = tau * sqrt_n * sigma_hat

    def _solve_gn_irls(
        a_start: np.ndarray,
        lam: float,
        p_dual: Optional[np.ndarray],
        n_gn: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        a_loc = a_start.copy()
        for _ in range(n_gn):
            u_loc, J_loc = forward_and_jacobian_1d_fvm(a_loc, f, u_left, u_right)
            r_loc = u_loc - u_obs
            jtj = J_loc.T @ J_loc
            jtr = J_loc.T @ r_loc
            rhs_base = jtj @ a_loc - jtr + (0.0 if p_dual is None else lam * p_dual)
            damp = 1e-6 * max(float(np.trace(jtj)) / n, 1e-14)

            a_sub = a_loc.copy()
            for _ in range(irls_steps):
                _, _, L_tv = _huber_tv_1d(a_sub, mu)
                H = jtj + lam * L_tv + damp * eye_n
                try:
                    cf = cho_factor(H, lower=True, check_finite=False)
                    a_sub = cho_solve(cf, rhs_base, check_finite=False)
                except np.linalg.LinAlgError:
                    a_sub = np.linalg.solve(H + 1e-3 * damp * eye_n, rhs_base)
                a_sub = np.clip(a_sub, a_min, a_max)

            tv_old, _, _ = _huber_tv_1d(a_loc, mu)
            breg_old = 0.0 if p_dual is None else -lam * float(np.dot(p_dual, a_loc))
            obj_old = 0.5 * float(np.dot(r_loc, r_loc)) + lam * tv_old + breg_old

            step = a_sub - a_loc
            if float(np.linalg.norm(step)) <= 1e-10 * max(float(np.linalg.norm(a_loc)), 1.0):
                break

            alpha = 1.0
            accepted = False
            for _ in range(8):
                a_try = np.clip(a_loc + alpha * step, a_min, a_max)
                u_try = forward_1d_fvm(a_try, f, u_left, u_right)
                r_try = u_try - u_obs
                tv_try, _, _ = _huber_tv_1d(a_try, mu)
                breg_try = 0.0 if p_dual is None else -lam * float(np.dot(p_dual, a_try))
                obj_try = 0.5 * float(np.dot(r_try, r_try)) + lam * tv_try + breg_try
                if obj_try <= obj_old + 1e-14:
                    a_loc = a_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        u_loc, J_loc = forward_and_jacobian_1d_fvm(a_loc, f, u_left, u_right)
        return a_loc, u_loc, J_loc

    # Outer IRGNM loop (decoupled from Bregman)
    lam = lam_0
    res_prev = float(np.linalg.norm(r_cur))
    outer_done = 0
    for k in range(max_outer):
        lam = max(lam_0 * (q ** k), lam_min)
        a_cand, u_cand, J_cand = _solve_gn_irls(a, lam, p_dual=None, n_gn=gn_steps)
        res_cand = float(np.linalg.norm(u_cand - u_obs))
        outer_done = k + 1
        a, u_cur, J_cur = a_cand, u_cand, J_cand

        if res_cand <= morozov_tol:
            break
        if (
            sigma_hat > 0.0
            and res_cand <= 1.25 * morozov_tol
            and (res_prev - res_cand) < 0.005 * res_prev
        ):
            break
        res_prev = res_cand
        if lam <= lam_min:
            break

    lam_final = lam
    res_before_breg = float(np.linalg.norm(u_cur - u_obs))

    # Post-processing Bregman debiasing at fixed (lam_final, mu)
    bregman_done = 0
    u_rms = max(float(np.linalg.norm(u_obs) / sqrt_n), 1e-12)
    if bregman_rounds > 0 and sigma_hat > 1e-5 * u_rms:
        p_dual = np.zeros(n, dtype=np.float64)
        for _ in range(bregman_rounds):
            g_nl = J_cur.T @ (u_cur - u_obs)
            p_dual = p_dual - g_nl / lam_final
            a_new, u_new, J_new = _solve_gn_irls(a, lam_final, p_dual=p_dual, n_gn=gn_steps)
            res_new = float(np.linalg.norm(u_new - u_obs))
            if res_new < 0.90 * sqrt_n * sigma_hat:
                break
            a, u_cur, J_cur = a_new, u_new, J_new
            bregman_done += 1

    info = {
        "sigma_hat": sigma_hat,
        "lambda_0": lam_0,
        "lambda_final": lam_final,
        "mu": float(mu),
        "outer_iters": float(outer_done),
        "bregman_rounds_done": float(bregman_done),
        "residual_before_bregman": res_before_breg,
        "residual_norm": float(np.linalg.norm(u_cur - u_obs)),
        "morozov_tol": float(morozov_tol),
    }
    return a, info


# =============================================================================
# 3. 2D Cell-Centered FVM Forward Solver & Exact Adjoint / Jacobian
# =============================================================================

def _eval_2d_bc(
    bc_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ny: int,
    nx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Dirichlet BCs at boundary face midpoints of an (ny, nx) grid."""
    hx = 1.0 / nx
    hy = 1.0 / ny
    xc = (np.arange(nx, dtype=np.float64) + 0.5) * hx
    yc = (np.arange(ny, dtype=np.float64) + 0.5) * hy

    g_left = np.asarray(bc_func(np.zeros(ny), yc), dtype=np.float64)
    g_right = np.asarray(bc_func(np.ones(ny), yc), dtype=np.float64)
    g_bottom = np.asarray(bc_func(xc, np.zeros(nx)), dtype=np.float64)
    g_top = np.asarray(bc_func(xc, np.ones(nx)), dtype=np.float64)
    return g_left, g_right, g_bottom, g_top


def _assemble_2d_fvm_sparse(
    a: np.ndarray,
    f: np.ndarray,
    g_left: np.ndarray,
    g_right: np.ndarray,
    g_bottom: np.ndarray,
    g_top: np.ndarray,
) -> Tuple[csc_matrix, np.ndarray]:
    """Assemble 2D cell-centered FVM matrix A(a) (SPD, 5-point stencil) and RHS."""
    ny, nx = a.shape
    n = ny * nx
    hx = 1.0 / nx
    hy = 1.0 / ny
    inv_hx2 = 1.0 / (hx * hx)
    inv_hy2 = 1.0 / (hy * hy)

    ax_face = 2.0 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:])
    tx = ax_face * inv_hx2
    ay_face = 2.0 * a[:-1, :] * a[1:, :] / (a[:-1, :] + a[1:, :])
    ty = ay_face * inv_hy2

    t_left = 2.0 * a[:, 0] * inv_hx2
    t_right = 2.0 * a[:, -1] * inv_hx2
    t_bottom = 2.0 * a[0, :] * inv_hy2
    t_top = 2.0 * a[-1, :] * inv_hy2

    diag = np.zeros((ny, nx), dtype=np.float64)
    diag[:, :-1] += tx
    diag[:, 1:] += tx
    diag[:-1, :] += ty
    diag[1:, :] += ty
    diag[:, 0] += t_left
    diag[:, -1] += t_right
    diag[0, :] += t_bottom
    diag[-1, :] += t_top

    rhs = f.astype(np.float64, copy=True)
    rhs[:, 0] += t_left * g_left
    rhs[:, -1] += t_right * g_right
    rhs[0, :] += t_bottom * g_bottom
    rhs[-1, :] += t_top * g_top

    idx_grid = np.arange(n, dtype=np.int32).reshape(ny, nx)
    rows = [idx_grid.ravel()]
    cols = [idx_grid.ravel()]
    vals = [diag.ravel()]

    l_idx = idx_grid[:, :-1].ravel()
    r_idx = idx_grid[:, 1:].ravel()
    tx_flat = (-tx).ravel()
    rows.extend([l_idx, r_idx])
    cols.extend([r_idx, l_idx])
    vals.extend([tx_flat, tx_flat])

    b_idx = idx_grid[:-1, :].ravel()
    t_idx = idx_grid[1:, :].ravel()
    ty_flat = (-ty).ravel()
    rows.extend([b_idx, t_idx])
    cols.extend([t_idx, b_idx])
    vals.extend([ty_flat, ty_flat])

    A = csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return A, rhs.ravel()


def forward_2d_fvm(
    a: np.ndarray,
    f: np.ndarray,
    bc_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Solve 2D elliptic PDE -div(a grad u) = f with cell-centered FVM."""
    a = np.asarray(a, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    ny, nx = a.shape
    g_l, g_r, g_b, g_t = _eval_2d_bc(bc_func, ny, nx)
    A, rhs = _assemble_2d_fvm_sparse(a, f, g_l, g_r, g_b, g_t)
    lu = splu(A)
    return lu.solve(rhs).reshape(ny, nx)


def forward_and_jacobian_2d_fvm(
    a: np.ndarray,
    f: np.ndarray,
    g_left: np.ndarray,
    g_right: np.ndarray,
    g_bottom: np.ndarray,
    g_top: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 2D FVM state u (ny, nx) and exact Jacobian J = du/da (N x N)."""
    ny, nx = a.shape
    n = ny * nx
    hx = 1.0 / nx
    hy = 1.0 / ny
    inv_hx2 = 1.0 / (hx * hx)
    inv_hy2 = 1.0 / (hy * hy)

    A, rhs = _assemble_2d_fvm_sparse(a, f, g_left, g_right, g_bottom, g_top)
    lu = splu(A)
    u = lu.solve(rhs).reshape(ny, nx)

    idx_grid = np.arange(n, dtype=np.int32).reshape(ny, nx)
    G = np.zeros((n, n), dtype=np.float64)

    denom_x = (a[:, :-1] + a[:, 1:]) ** 2
    dax_l = (2.0 * (a[:, 1:] ** 2) / denom_x).ravel()
    dax_r = (2.0 * (a[:, :-1] ** 2) / denom_x).ravel()
    du_x = ((u[:, :-1] - u[:, 1:]) * inv_hx2).ravel()
    li = idx_grid[:, :-1].ravel()
    ri = idx_grid[:, 1:].ravel()
    G[li, li] -= dax_l * du_x
    G[ri, li] += dax_l * du_x
    G[li, ri] -= dax_r * du_x
    G[ri, ri] += dax_r * du_x

    denom_y = (a[:-1, :] + a[1:, :]) ** 2
    day_b = (2.0 * (a[1:, :] ** 2) / denom_y).ravel()
    day_t = (2.0 * (a[:-1, :] ** 2) / denom_y).ravel()
    du_y = ((u[:-1, :] - u[1:, :]) * inv_hy2).ravel()
    bi = idx_grid[:-1, :].ravel()
    ti = idx_grid[1:, :].ravel()
    G[bi, bi] -= day_b * du_y
    G[ti, bi] += day_b * du_y
    G[bi, ti] -= day_t * du_y
    G[ti, ti] += day_t * du_y

    i_left = idx_grid[:, 0]
    i_right = idx_grid[:, -1]
    i_bottom = idx_grid[0, :]
    i_top = idx_grid[-1, :]
    G[i_left, i_left] -= 2.0 * inv_hx2 * (u[:, 0] - g_left)
    G[i_right, i_right] -= 2.0 * inv_hx2 * (u[:, -1] - g_right)
    G[i_bottom, i_bottom] -= 2.0 * inv_hy2 * (u[0, :] - g_bottom)
    G[i_top, i_top] -= 2.0 * inv_hy2 * (u[-1, :] - g_top)

    J = lu.solve(G)
    return u, J


# =============================================================================
# 4. 2D Exact-Interface P0 Weak Form with C^2 Compactly Supported Windows
# =============================================================================

_GL5_X_REF, _GL5_W_REF = np.polynomial.legendre.leggauss(5)
_GL5_X = 0.5 * (_GL5_X_REF + 1.0)
_GL5_W = 0.5 * _GL5_W_REF


def _c2_bump_1d(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C^2 compactly supported polynomial bump w(s) = (1 - s^2)_+^3 and derivatives."""
    mask = np.abs(s) < 1.0
    w = np.zeros_like(s, dtype=np.float64)
    dw = np.zeros_like(s, dtype=np.float64)
    d2w = np.zeros_like(s, dtype=np.float64)
    sm = s[mask]
    om = 1.0 - sm * sm
    w[mask] = om * om * om
    dw[mask] = -6.0 * sm * om * om
    d2w[mask] = -6.0 * om * (1.0 - 5.0 * sm * sm)
    return w, dw, d2w


def build_2d_weak_form_p0(
    u: Union[np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]],
    f: Union[np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]],
    ny: int,
    nx: int,
    radii_cells: Sequence[int] = (2, 3),
    include_boundary_terms: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble the exact-interface P0 weak-form linear system M(u) a = b."""
    hx = 1.0 / nx
    hy = 1.0 / ny
    u_is_callable = callable(u)
    f_is_callable = callable(f)
    if not u_is_callable:
        u_arr = np.asarray(u, dtype=np.float64)
        assert u_arr.shape == (ny, nx)
    if not f_is_callable:
        f_arr = np.asarray(f, dtype=np.float64)
        assert f_arr.shape == (ny, nx)

    x_edges = np.linspace(0.0, 1.0, nx + 1)
    y_edges = np.linspace(0.0, 1.0, ny + 1)
    xq_cells = x_edges[:-1, None] + hx * _GL5_X[None, :]
    yq_cells = y_edges[:-1, None] + hy * _GL5_X[None, :]
    wx = hx * _GL5_W
    wy = hy * _GL5_W

    windows = []
    for r in radii_cells:
        rx = r * hx
        ry = r * hy
        for jy in range(r, ny - r + 1):
            ym = jy * hy
            j0, j1 = jy - r, jy + r
            for ix in range(r, nx - r + 1):
                xm = ix * hx
                i0, i1 = ix - r, ix + r
                windows.append((xm, ym, rx, ry, i0, i1, j0, j1))

    m_count = len(windows)
    n_cells = ny * nx
    M = np.zeros((m_count, n_cells), dtype=np.float64)
    b = np.zeros(m_count, dtype=np.float64)

    if not u_is_callable:
        u_xface = np.zeros((ny, nx + 1), dtype=np.float64)
        u_xface[:, 1:-1] = 0.5 * (u_arr[:, :-1] + u_arr[:, 1:])
        u_xface[:, 0] = u_arr[:, 0]
        u_xface[:, -1] = u_arr[:, -1]

        u_yface = np.zeros((ny + 1, nx), dtype=np.float64)
        u_yface[1:-1, :] = 0.5 * (u_arr[:-1, :] + u_arr[1:, :])
        u_yface[0, :] = u_arr[0, :]
        u_yface[-1, :] = u_arr[-1, :]

    for m_idx, (xm, ym, rx, ry, i0, i1, j0, j1) in enumerate(windows):
        inv_rx = 1.0 / rx
        inv_ry = 1.0 / ry
        inv_rx2 = inv_rx * inv_rx
        inv_ry2 = inv_ry * inv_ry

        sx_q = (xq_cells[i0:i1] - xm) * inv_rx
        sy_q = (yq_cells[j0:j1] - ym) * inv_ry
        wx_v, _, d2wx_v = _c2_bump_1d(sx_q)
        wy_v, _, d2wy_v = _c2_bump_1d(sy_q)

        sx_e = (x_edges[i0 : i1 + 1] - xm) * inv_rx
        sy_e = (y_edges[j0 : j1 + 1] - ym) * inv_ry
        _, dwx_e, _ = _c2_bump_1d(sx_e)
        _, dwy_e, _ = _c2_bump_1d(sy_e)
        dwx_e *= inv_rx
        dwy_e *= inv_ry

        ny_loc = j1 - j0
        nx_loc = i1 - i0

        if u_is_callable:
            X_q = np.broadcast_to(
                xq_cells[i0:i1][None, None, :, :], (ny_loc, 5, nx_loc, 5)
            )
            Y_q = np.broadcast_to(
                yq_cells[j0:j1][:, :, None, None], (ny_loc, 5, nx_loc, 5)
            )
            U_q = np.asarray(u(X_q, Y_q), dtype=np.float64)
            lap_phi = (
                d2wx_v[None, None, :, :] * inv_rx2 * wy_v[:, :, None, None]
                + wx_v[None, None, :, :] * d2wy_v[:, :, None, None] * inv_ry2
            )
            w2d = wy[None, :, None, None] * wx[None, None, None, :]
            vol_term = -np.sum(U_q * lap_phi * w2d, axis=(1, 3))

            if include_boundary_terms:
                X_ve = np.broadcast_to(
                    x_edges[i0 : i1 + 1][None, None, :], (ny_loc, 5, nx_loc + 1)
                )
                Y_ve = np.broadcast_to(
                    yq_cells[j0:j1][:, :, None], (ny_loc, 5, nx_loc + 1)
                )
                U_ve = np.asarray(u(X_ve, Y_ve), dtype=np.float64)
                int_ve = np.sum(
                    U_ve * wy_v[:, :, None] * wy[None, :, None], axis=1
                ) * dwx_e[None, :]
                bnd_x = int_ve[:, 1:] - int_ve[:, :-1]

                X_he = np.broadcast_to(
                    xq_cells[i0:i1][None, :, :], (ny_loc + 1, nx_loc, 5)
                )
                Y_he = np.broadcast_to(
                    y_edges[j0 : j1 + 1][:, None, None], (ny_loc + 1, nx_loc, 5)
                )
                U_he = np.asarray(u(X_he, Y_he), dtype=np.float64)
                int_he = np.sum(
                    U_he * wx_v[None, :, :] * wx[None, None, :], axis=2
                ) * dwy_e[:, None]
                bnd_y = int_he[1:, :] - int_he[:-1, :]
                cell_contrib = vol_term + bnd_x + bnd_y
            else:
                cell_contrib = vol_term
        else:
            int_wx = wx_v @ wx
            int_wy = wy_v @ wy
            int_d2wx = (d2wx_v @ wx) * inv_rx2
            int_d2wy = (d2wy_v @ wy) * inv_ry2

            int_lap = int_wy[:, None] * int_d2wx[None, :] + int_d2wy[:, None] * int_wx[None, :]
            vol_term = -u_arr[j0:j1, i0:i1] * int_lap

            if include_boundary_terms:
                fx_flux = int_wy[:, None] * dwx_e[None, :] * u_xface[j0:j1, i0 : i1 + 1]
                bnd_x = fx_flux[:, 1:] - fx_flux[:, :-1]
                fy_flux = dwy_e[:, None] * int_wx[None, :] * u_yface[j0 : j1 + 1, i0:i1]
                bnd_y = fy_flux[1:, :] - fy_flux[:-1, :]
                cell_contrib = vol_term + bnd_x + bnd_y
            else:
                cell_contrib = vol_term

        if f_is_callable:
            X_q = np.broadcast_to(
                xq_cells[i0:i1][None, None, :, :], (ny_loc, 5, nx_loc, 5)
            )
            Y_q = np.broadcast_to(
                yq_cells[j0:j1][:, :, None, None], (ny_loc, 5, nx_loc, 5)
            )
            F_q = np.asarray(f(X_q, Y_q), dtype=np.float64)
            phi_q = wx_v[None, None, :, :] * wy_v[:, :, None, None]
            w2d = wy[None, :, None, None] * wx[None, None, None, :]
            bm = float(np.sum(F_q * phi_q * w2d))
        else:
            int_wx = wx_v @ wx
            int_wy = wy_v @ wy
            int_phi = int_wy[:, None] * int_wx[None, :]
            bm = float(np.sum(f_arr[j0:j1, i0:i1] * int_phi))

        scale = 1.0 / (rx * ry)
        row_view = M[m_idx].reshape(ny, nx)
        row_view[j0:j1, i0:i1] = cell_contrib * scale
        b[m_idx] = bm * scale

    return M, b


# =============================================================================
# 5. 2D Isotropic TV-ADMM Warm Start & 3-5 Step Adjoint OLS Huber-TV Refinement
# =============================================================================

def _build_2d_grad_matrices(ny: int, nx: int) -> Tuple[csc_matrix, csc_matrix]:
    """Build forward-difference matrices Dx, Dy (N x N) with zero Neumann padding."""
    n = ny * nx
    idx = np.arange(n, dtype=np.int32).reshape(ny, nx)

    r_x = idx[:, :-1].ravel()
    c_x1 = idx[:, 1:].ravel()
    Dx = csc_matrix(
        (
            np.concatenate([-np.ones(r_x.size), np.ones(r_x.size)]),
            (np.concatenate([r_x, r_x]), np.concatenate([r_x, c_x1])),
        ),
        shape=(n, n),
    )

    r_y = idx[:-1, :].ravel()
    c_y1 = idx[1:, :].ravel()
    Dy = csc_matrix(
        (
            np.concatenate([-np.ones(r_y.size), np.ones(r_y.size)]),
            (np.concatenate([r_y, r_y]), np.concatenate([r_y, c_y1])),
        ),
        shape=(n, n),
    )
    return Dx, Dy


def _iso_huber_tv_2d(
    a_flat: np.ndarray,
    Dx: csc_matrix,
    Dy: csc_matrix,
    mu: float,
) -> Tuple[float, csc_matrix]:
    """Evaluate 2D isotropic Huber-TV value and IRLS matrix Dx^T W Dx + Dy^T W Dy."""
    gx = Dx @ a_flat
    gy = Dy @ a_flat
    gnorm = np.sqrt(gx * gx + gy * gy)
    quad = gnorm <= mu
    val = float(np.sum(np.where(quad, 0.5 * gnorm * gnorm / mu, gnorm - 0.5 * mu)))
    w = 1.0 / np.maximum(gnorm, mu)
    W = diags(w, format="csc")
    L = (Dx.T @ W @ Dx) + (Dy.T @ W @ Dy)
    return val, L


def _solve_2d_tv_admm(
    M: np.ndarray,
    b: np.ndarray,
    ny: int,
    nx: int,
    lam_tv: float,
    a_min: float,
    a_max: float,
    rho: Optional[float] = None,
    max_iter: int = 80,
) -> np.ndarray:
    """Fast Cholesky-cached isotropic TV-ADMM solver for min 0.5||M a - b||^2 + lam TV(a)."""
    n = ny * nx
    Dx, Dy = _build_2d_grad_matrices(ny, nx)
    DtD = (Dx.T @ Dx + Dy.T @ Dy).toarray()
    MtM = M.T @ M
    Mtb = M.T @ b

    scale = max(float(np.trace(MtM)) / n, 1e-12)
    if rho is None:
        rho = max(5.0 * lam_tv, 0.05 * scale)

    eps_stab = 1e-6 * scale
    sys_mat = MtM + rho * DtD + eps_stab * np.eye(n, dtype=np.float64)
    cf = cho_factor(sys_mat, lower=True, check_finite=False)

    m_ones = M.sum(axis=1)
    denom = float(np.dot(m_ones, m_ones))
    c0 = float(np.dot(m_ones, b) / denom) if denom > 1e-12 else 1.5
    c0 = float(np.clip(c0, a_min, a_max))
    a = np.full(n, c0, dtype=np.float64)

    zx = np.zeros(n, dtype=np.float64)
    zy = np.zeros(n, dtype=np.float64)
    ux = np.zeros(n, dtype=np.float64)
    uy = np.zeros(n, dtype=np.float64)

    thresh = lam_tv / rho
    for _ in range(max_iter):
        rhs = Mtb + rho * (Dx.T @ (zx - ux) + Dy.T @ (zy - uy))
        a = np.clip(cho_solve(cf, rhs, check_finite=False), a_min, a_max)

        vx = Dx @ a + ux
        vy = Dy @ a + uy
        vnorm = np.sqrt(vx * vx + vy * vy)
        shrink = np.maximum(0.0, 1.0 - thresh / np.maximum(vnorm, 1e-15))
        zx = shrink * vx
        zy = shrink * vy

        ux += (Dx @ a) - zx
        uy += (Dy @ a) - zy

    return a.reshape(ny, nx)


def solve_2d_weak_p0_tv_admm(
    u_obs: np.ndarray,
    f: np.ndarray,
    bc_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    radii_cells: Sequence[int] = (2, 3),
    a_min: float = 0.1,
    a_max: float = 15.0,
    lam_admm: Optional[float] = None,
    ols_steps: int = 5,
    irls_steps: int = 8,
    lam_ols: Optional[float] = None,
    mu_ols: Optional[float] = None,
    sigma_hat: Optional[float] = None,
    return_warm: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    u_obs = np.asarray(u_obs, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    ny, nx = u_obs.shape
    n = ny * nx
    u_obs_flat = u_obs.ravel()

    if sigma_hat is None:
        sigma_hat = estimate_noise_mad4_2d(u_obs)
    sigma_hat = float(max(sigma_hat, 0.0))

    M, b = build_2d_weak_form_p0(
        u_obs, f, ny, nx, radii_cells=radii_cells, include_boundary_terms=True
    )
    m_scale = float(np.linalg.norm(M.T @ b, ord=np.inf))
    if lam_admm is None:
        lam_admm = 0.04 * max(m_scale, 1e-12)

    a_warm = _solve_2d_tv_admm(
        M, b, ny, nx, lam_tv=lam_admm, a_min=a_min, a_max=a_max, max_iter=80
    )

    g_l, g_r, g_b, g_t = _eval_2d_bc(bc_func, ny, nx)
    Dx, Dy = _build_2d_grad_matrices(ny, nx)
    eye_n = np.eye(n, dtype=np.float64)

    a = a_warm.copy()
    u_cur, J_cur = forward_and_jacobian_2d_fvm(a, f, g_l, g_r, g_b, g_t)
    r_cur = u_cur.ravel() - u_obs_flat
    warm_res_norm = float(np.linalg.norm(r_cur))

    if mu_ols is None:
        mu_ols = 0.002 * max(float(np.median(a)), 0.5)

    col_norms = np.linalg.norm(J_cur, axis=0)
    med_col = max(float(np.median(col_norms)), 1e-12)
    if lam_ols is None:
        if sigma_hat > 1e-12:
            lam_ols = 2.5 * med_col * sigma_hat
        else:
            lam_ols = 1e-7 * med_col * max(warm_res_norm, 1e-12)

    n_ols = max(3, min(int(ols_steps), 5))
    breg_start = max(2, n_ols - 2)
    p_dual = np.zeros(n, dtype=np.float64)
    use_breg = False
    ols_done = 0

    for outer in range(n_ols):
        if outer > 0:
            u_cur, J_cur = forward_and_jacobian_2d_fvm(a, f, g_l, g_r, g_b, g_t)
            r_cur = u_cur.ravel() - u_obs_flat

        if outer == breg_start and sigma_hat > 1e-12:
            p_dual = -(J_cur.T @ r_cur) / lam_ols
            use_breg = True

        jtj = J_cur.T @ J_cur
        jtr = J_cur.T @ r_cur
        a_k = a.ravel().copy()
        rhs_base = jtj @ a_k - jtr + (lam_ols * p_dual if use_breg else 0.0)
        damp = 1e-6 * max(float(np.trace(jtj)) / n, 1e-14)

        a_sub = a_k.copy()
        for _ in range(irls_steps):
            _, L_tv = _iso_huber_tv_2d(a_sub, Dx, Dy, mu_ols)
            H = jtj + lam_ols * L_tv.toarray() + damp * eye_n
            try:
                cf = cho_factor(H, lower=True, check_finite=False)
                a_sub = cho_solve(cf, rhs_base, check_finite=False)
            except np.linalg.LinAlgError:
                a_sub = np.linalg.solve(H + 1e-3 * damp * eye_n, rhs_base)
            a_sub = np.clip(a_sub, a_min, a_max)

        tv_old, _ = _iso_huber_tv_2d(a_k, Dx, Dy, mu_ols)
        breg_old = -lam_ols * float(np.dot(p_dual, a_k)) if use_breg else 0.0
        obj_old = 0.5 * float(np.dot(r_cur, r_cur)) + lam_ols * tv_old + breg_old

        step = a_sub - a_k
        alpha = 1.0
        for _ in range(6):
            a_try_flat = np.clip(a_k + alpha * step, a_min, a_max)
            a_try = a_try_flat.reshape(ny, nx)
            u_try = forward_2d_fvm(a_try, f, bc_func)
            r_try = u_try.ravel() - u_obs_flat
            tv_try, _ = _iso_huber_tv_2d(a_try_flat, Dx, Dy, mu_ols)
            breg_try = -lam_ols * float(np.dot(p_dual, a_try_flat)) if use_breg else 0.0
            obj_try = 0.5 * float(np.dot(r_try, r_try)) + lam_ols * tv_try + breg_try
            if obj_try <= obj_old + 1e-12:
                a = a_try
                break
            alpha *= 0.5
        ols_done = outer + 1

    final_res_norm = float(np.linalg.norm(forward_2d_fvm(a, f, bc_func).ravel() - u_obs_flat))
    info: Dict[str, object] = {
        "sigma_hat": sigma_hat,
        "lam_admm": float(lam_admm),
        "lam_ols": float(lam_ols),
        "mu_ols": float(mu_ols),
        "ols_steps_done": float(ols_done),
        "warm_residual_norm": warm_res_norm,
        "final_residual_norm": final_res_norm,
    }
    if return_warm:
        info["a_warm"] = a_warm
    return a, info
