"""
v4.1 Core Algorithms for Project 05: spatial-heat-recovery.

Implements all four peer-review Must-Fix items:
1. 2D isotropic-compatible separable skeletons:
   - Multiplicative separable skeleton a_x(x) a_y(y) via 1D generalized eigendecomposition (GEVP)
   - Homogenized scalar skeleton a_bar * (-Delta_h) via 2D DST
   - Plus v3 additive anisotropic skeleton diag(a_x(x), a_y(y)) for direct ablation
2. 2D weak-form Galerkin equation-error inversion (double integration by parts,
   zero derivatives on u_obs) vs. v3 strong-form finite-difference equation error.
3. 1D penalty-form Bregman debiasing with explicit active-set normal-cone
   multiplier nu^(1), log-lambda Illinois root-finding for Morozov discrepancy,
   and single-layer smooth Huber-TV regularization.
4. Banded-base + rank-K Woodbury solver for SOC-constrained interior-point
   methods (plus a full Morozov SOC-IPM driver) and pre-inversion joint (a, q)
   identifiability diagnostics.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.fft import dst, idst
from scipy.optimize import minimize
from scipy.sparse.linalg import cg, spsolve


# =============================================================================
# Module 1: 2D Isotropic-Compatible Separable Skeletons
# =============================================================================

def build_2d_isotropic_matrix(a_grid: np.ndarray) -> sparse.csc_matrix:
    """
    Assemble 2D finite-volume / symmetric finite-difference stiffness matrix
    for -div(a(x,y) grad u) = f on (0,1)^2 with homogeneous Dirichlet BCs.

    Parameters
    ----------
    a_grid : ndarray of shape (ny, nx)
        Isotropic scalar diffusivity evaluated at interior grid points
        x_j = (j+1)*h, y_i = (i+1)*h, h = 1/(n+1).
    """
    ny, nx = a_grid.shape
    assert ny == nx, "Square grid expected."
    n = nx
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)

    # Pad boundary values smoothly by nearest interior (or exact Dirichlet boundary extrapolation)
    a_pad = np.pad(a_grid, 1, mode="edge")

    # Face diffusivities (arithmetic mean across cell interfaces)
    ax_e = 0.5 * (a_pad[1:-1, 1:-1] + a_pad[1:-1, 2:])   # (n, n) east face
    ax_w = 0.5 * (a_pad[1:-1, 1:-1] + a_pad[1:-1, :-2])  # (n, n) west face
    ay_n = 0.5 * (a_pad[1:-1, 1:-1] + a_pad[2:, 1:-1])   # (n, n) north face
    ay_s = 0.5 * (a_pad[1:-1, 1:-1] + a_pad[:-2, 1:-1])  # (n, n) south face

    diag_main = (ax_e + ax_w + ay_n + ay_s).ravel() * inv_h2

    # East/West off-diagonals (offset +-1, zeroed across row wraps)
    off_x = -ax_e[:, :-1].ravel() * inv_h2
    idx_e = np.arange(n * n).reshape(n, n)[:, :-1].ravel()

    # North/South off-diagonals (offset +-n)
    off_y = -ay_n[:-1, :].ravel() * inv_h2
    idx_n = np.arange(n * n).reshape(n, n)[:-1, :].ravel()

    rows = np.concatenate([np.arange(n * n), idx_e, idx_e + 1, idx_n, idx_n + n])
    cols = np.concatenate([np.arange(n * n), idx_e + 1, idx_e, idx_n + n, idx_n])
    vals = np.concatenate([diag_main, off_x, off_x, off_y, off_y])

    return sparse.csc_matrix((vals, (rows, cols)), shape=(n * n, n * n))


def build_1d_stiffness(a_vec: np.ndarray) -> np.ndarray:
    """
    Assemble 1D symmetric stiffness matrix K(a) for -d/dx(a(x) du/dx) on (0,1)
    with homogeneous Dirichlet BCs on n interior nodes.
    """
    n = len(a_vec)
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)
    a_pad = np.pad(a_vec, 1, mode="edge")
    a_r = 0.5 * (a_pad[1:-1] + a_pad[2:])
    a_l = 0.5 * (a_pad[1:-1] + a_pad[:-2])

    K = np.zeros((n, n), dtype=np.float64)
    np.fill_diagonal(K, (a_r + a_l) * inv_h2)
    off = -a_r[:-1] * inv_h2
    K[np.arange(n - 1), np.arange(1, n)] = off
    K[np.arange(1, n), np.arange(n - 1)] = off
    return K


def solve_2d_true_isotropic(a_grid: np.ndarray, f_grid: np.ndarray) -> np.ndarray:
    """Solve -div(a grad u) = f accurately via sparse direct solve."""
    L = build_2d_isotropic_matrix(a_grid)
    u_vec = spsolve(L, f_grid.ravel())
    return u_vec.reshape(a_grid.shape)


def fit_additive_anisotropic_v3(a_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    v3 additive Kronecker-sum skeleton: L_add = I_y (x) K_x(a_x) + K_y(a_y) (x) I_x,
    which physically represents the ANISOTROPIC tensor diag(a_x(x), a_y(y)).
    Optimal L2 marginal projections: a_x(x) = mean_y a(x,y), a_y(y) = mean_x a(x,y).
    """
    ax = np.mean(a_grid, axis=0)
    ay = np.mean(a_grid, axis=1)
    return ax, ay


def solve_2d_additive_v3(ax: np.ndarray, ay: np.ndarray, f_grid: np.ndarray) -> np.ndarray:
    """Fast Kronecker-sum eigensolve for v3 additive anisotropic skeleton."""
    Kx = build_1d_stiffness(ax)
    Ky = build_1d_stiffness(ay)
    lam_x, Vx = linalg.eigh(Kx)
    lam_y, Vy = linalg.eigh(Ky)
    F_hat = Vy.T @ f_grid @ Vx
    U_hat = F_hat / (lam_y[:, None] + lam_x[None, :])
    return Vy @ U_hat @ Vx.T


def fit_multiplicative_isotropic_v4(a_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    v4.1 isotropic-compatible multiplicative separable skeleton:
        a_mul(x, y) = a_x(x) * a_y(y),
    fitted via rank-1 SVD of positive field a_grid (strictly isotropic scalar field).
    """
    U, s, Vt = linalg.svd(a_grid, full_matrices=False)
    u1 = U[:, 0]
    v1 = Vt[0, :]
    # Ensure both factors are strictly positive
    if np.mean(u1) < 0:
        u1 = -u1
        v1 = -v1
    ay = np.sqrt(s[0]) * np.maximum(u1, 1e-8)
    ax = np.sqrt(s[0]) * np.maximum(v1, 1e-8)
    a_mul = np.outer(ay, ax)
    return ax, ay, a_mul


class MultiplicativeSkeleton2D:
    """
    v4.1 Multiplicative Separable Isotropic Skeleton:
        L_mul = M_y(a_y) (x) K_x(a_x) + K_y(a_y) (x) M_x(a_x)
    diagonalized exactly via two 1D generalized eigenvalue problems (GEVPs):
        K_x V_x = M_x V_x Lambda_x,   V_x^T M_x V_x = I
        K_y V_y = M_y V_y Lambda_y,   V_y^T M_y V_y = I
    so (V_y^T (x) V_x^T) L_mul (V_y (x) V_x) = I (x) Lambda_x + Lambda_y (x) I.
    """

    def __init__(self, ax: np.ndarray, ay: np.ndarray):
        self.ax = ax.copy()
        self.ay = ay.copy()
        self.Kx = build_1d_stiffness(ax)
        self.Ky = build_1d_stiffness(ay)
        Mx = np.diag(ax)
        My = np.diag(ay)
        self.lam_x, self.Vx = linalg.eigh(self.Kx, Mx)
        self.lam_y, self.Vy = linalg.eigh(self.Ky, My)
        self.inv_denom = 1.0 / (self.lam_y[:, None] + self.lam_x[None, :])

    def solve(self, f_grid: np.ndarray) -> np.ndarray:
        F_hat = self.Vy.T @ f_grid @ self.Vx
        U_hat = F_hat * self.inv_denom
        return self.Vy @ U_hat @ self.Vx.T


class HomogenizedSkeleton2D:
    """
    v4.1 Homogenized Scalar Skeleton:
        L_hom = a_bar * (-Delta_h),
    solved in O(N^2 log N) via 2D Type-I Discrete Sine Transform (DST-I).
    """

    def __init__(self, a_grid: np.ndarray, mode: str = "geometric"):
        ny, nx = a_grid.shape
        assert ny == nx
        self.n = nx
        if mode == "harmonic":
            self.a_bar = float(1.0 / np.mean(1.0 / a_grid))
        elif mode == "arithmetic":
            self.a_bar = float(np.mean(a_grid))
        else:
            self.a_bar = float(np.exp(np.mean(np.log(a_grid))))
        h = 1.0 / (self.n + 1)
        k = np.arange(1, self.n + 1)
        lam_1d = (4.0 / (h * h)) * np.sin(0.5 * np.pi * k / (self.n + 1)) ** 2
        self.inv_denom = 1.0 / (self.a_bar * (lam_1d[:, None] + lam_1d[None, :]))

    def solve(self, f_grid: np.ndarray) -> np.ndarray:
        F_hat = dst(dst(f_grid, type=1, axis=0, norm="ortho"), type=1, axis=1, norm="ortho")
        U_hat = F_hat * self.inv_denom
        return idst(idst(U_hat, type=1, axis=1, norm="ortho"), type=1, axis=0, norm="ortho")


def solve_2d_pcg_with_skeleton(
    a_grid: np.ndarray,
    f_grid: np.ndarray,
    skeleton: str = "multiplicative",
    rtol: float = 1e-10,
    maxiter: int = 100,
) -> Tuple[np.ndarray, int, float]:
    """
    Solve exact isotropic -div(a grad u) = f using PCG preconditioned by
    either the v4.1 multiplicative GEVP skeleton or the homogenized DST skeleton.
    """
    t0 = time.perf_counter()
    L = build_2d_isotropic_matrix(a_grid)
    shape = a_grid.shape

    if skeleton == "multiplicative":
        ax, ay, _ = fit_multiplicative_isotropic_v4(a_grid)
        precond = MultiplicativeSkeleton2D(ax, ay)
    elif skeleton == "homogenized":
        precond = HomogenizedSkeleton2D(a_grid, mode="geometric")
    else:
        raise ValueError(f"Unknown skeleton: {skeleton}")

    M_op = sparse.linalg.LinearOperator(
        (L.shape[0], L.shape[1]),
        matvec=lambda v: precond.solve(v.reshape(shape)).ravel(),
        dtype=np.float64,
    )

    iters = 0

    def _cb(_xk):
        nonlocal iters
        iters += 1

    u_vec, info = cg(L, f_grid.ravel(), rtol=rtol, maxiter=maxiter, M=M_op, callback=_cb)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if info != 0:
        raise RuntimeError(f"PCG did not converge (info={info})")
    return u_vec.reshape(shape), iters, elapsed_ms


# =============================================================================
# Module 2: 2D Weak-Form Galerkin Equation Error vs. Strong-Form Direct Diff
# =============================================================================

def _cosine_basis_2d(
    x: np.ndarray, y: np.ndarray, deg: int
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    2D tensor-product cosine basis psi_{p,q}(x,y) = cos(p*pi*x)*cos(q*pi*y),
    0 <= p, q <= deg, along with analytical x- and y-derivatives.
    """
    X, Y = np.meshgrid(x, y)
    psis, dpsi_dx, dpsi_dy = [], [], []
    for p in range(deg + 1):
        cx = np.cos(p * np.pi * X)
        sx = -p * np.pi * np.sin(p * np.pi * X)
        for q in range(deg + 1):
            cy = np.cos(q * np.pi * Y)
            sy = -q * np.pi * np.sin(q * np.pi * Y)
            psis.append(cx * cy)
            dpsi_dx.append(sx * cy)
            dpsi_dy.append(cx * sy)
    return psis, dpsi_dx, dpsi_dy


def recover_2d_strong_form_v3(
    u_obs: np.ndarray,
    f_grid: np.ndarray,
    deg: int = 3,
    reg_lambda: float = 1e-4,
    a_min: float = 0.05,
) -> np.ndarray:
    """
    v3 strong-form equation-error baseline: directly applies 2D finite
    differences to u_obs to assemble -div(psi_j grad u_obs) = f.
    At SNR 20 dB, O(h^{-2}) differentiation of noise causes severe EIV bias.
    """
    ny, nx = u_obs.shape
    h = 1.0 / (nx + 1)
    x = np.linspace(h, 1.0 - h, nx)
    y = np.linspace(h, 1.0 - h, ny)

    psis, _, _ = _cosine_basis_2d(x, y, deg)
    n_basis = len(psis)
    n_pts = ny * nx

    # Assemble columns A[:, j] = L(psi_j) @ u_obs directly using strong-form FD
    A = np.zeros((n_pts, n_basis), dtype=np.float64)
    u_vec = u_obs.ravel()
    for j, psi in enumerate(psis):
        L_j = build_2d_isotropic_matrix(psi)
        A[:, j] = L_j @ u_vec
    b = f_grid.ravel()

    # Smoothness penalty on basis coefficients (higher modes penalized more)
    pen = np.array([
        1.0 + (p * p + q * q) ** 2
        for p in range(deg + 1)
        for q in range(deg + 1)
    ], dtype=np.float64)
    pen[0] = 0.0  # do not penalize constant mode

    H = A.T @ A + reg_lambda * np.diag(pen)
    g = A.T @ b
    c = linalg.solve(H, g, assume_a="pos")

    a_rec = np.zeros_like(u_obs)
    for j, psi in enumerate(psis):
        a_rec += c[j] * psi
    return np.maximum(a_rec, a_min)


def recover_2d_weak_galerkin_v4(
    u_obs: np.ndarray,
    f_grid: np.ndarray,
    deg: int = 3,
    n_test_1d: int = 6,
    reg_lambda: float = 1e-5,
    a_min: float = 0.05,
) -> np.ndarray:
    """
    v4.1 Weak-Form Galerkin Equation Error (Double Integration by Parts):
    For smooth test functions phi_m in H_0^1(Omega) and smooth basis psi_j:
        int_Omega a grad(u) . grad(phi_m) dx = -int_Omega u div(a grad phi_m) dx
                                              = int_Omega f phi_m dx.
    Because u_obs is NEVER differentiated (only integrated against analytical
    smooth functions div(psi_j grad phi_m)), white noise is averaged down by
    O(h) instead of amplified by O(h^{-2}), eliminating EIV blowup at SNR 20 dB.
    """
    ny, nx = u_obs.shape
    h = 1.0 / (nx + 1)
    x = np.linspace(h, 1.0 - h, nx)
    y = np.linspace(h, 1.0 - h, ny)
    X, Y = np.meshgrid(x, y)

    psis, dpsi_dx, dpsi_dy = _cosine_basis_2d(x, y, deg)
    n_basis = len(psis)
    n_test = n_test_1d * n_test_1d

    A_w = np.zeros((n_test, n_basis), dtype=np.float64)
    b_w = np.zeros(n_test, dtype=np.float64)
    w_quad = h * h

    m = 0
    for kx in range(1, n_test_1d + 1):
        sx = np.sin(kx * np.pi * X)
        cx = kx * np.pi * np.cos(kx * np.pi * X)
        for ky in range(1, n_test_1d + 1):
            sy = np.sin(ky * np.pi * Y)
            cy = ky * np.pi * np.cos(ky * np.pi * Y)

            phi = sx * sy
            dphi_dx = cx * sy
            dphi_dy = sx * cy
            lap_phi = -((kx * np.pi) ** 2 + (ky * np.pi) ** 2) * phi

            # Normalize test function in H^1 norm so all modes have balanced weight
            h1_scale = 1.0 / math.sqrt((kx * np.pi) ** 2 + (ky * np.pi) ** 2)
            b_w[m] = h1_scale * w_quad * np.sum(f_grid * phi)

            for j in range(n_basis):
                # div(psi_j grad phi) = grad(psi_j) . grad(phi) + psi_j * lap(phi)
                div_term = dpsi_dx[j] * dphi_dx + dpsi_dy[j] * dphi_dy + psis[j] * lap_phi
                A_w[m, j] = -h1_scale * w_quad * np.sum(u_obs * div_term)
            m += 1

    pen = np.array([
        (p * p + q * q) ** 2
        for p in range(deg + 1)
        for q in range(deg + 1)
    ], dtype=np.float64)
    pen[0] = 0.0

    # Solve regularized weak-form normal equations, then enforce box lower bound
    H = A_w.T @ A_w + reg_lambda * np.diag(pen)
    g = A_w.T @ b_w
    c = linalg.solve(H, g, assume_a="pos")

    a_rec = np.zeros_like(u_obs)
    for j, psi in enumerate(psis):
        a_rec += c[j] * psi
    return np.maximum(a_rec, a_min)


# =============================================================================
# Module 3: 1D Penalty-Form Bregman Debiasing + Normal Cone + Illinois Search
# =============================================================================

def huber_tv_value_and_grad(x: np.ndarray, mu: float = 1e-2) -> Tuple[float, np.ndarray]:
    """
    Single-layer smooth Huber-TV functional:
        J_mu(x) = sum_i h_mu(x_{i+1} - x_i),
    where h_mu(t) = t^2 / (2 mu) if |t| <= mu else |t| - mu/2.
    """
    d = np.diff(x)
    abs_d = np.abs(d)
    quad = abs_d <= mu
    val = float(np.sum(np.where(quad, 0.5 * d * d / mu, abs_d - 0.5 * mu)))
    phi_p = np.where(quad, d / mu, np.sign(d))
    grad = np.zeros_like(x)
    grad[:-1] -= phi_p
    grad[1:] += phi_p
    return val, grad


def solve_1d_box_huber_tv(
    A: np.ndarray,
    b: np.ndarray,
    lam: float,
    a_min: float,
    a_max: float,
    mu: float = 1e-2,
    p_shift: Optional[np.ndarray] = None,
    x0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Solve box-constrained single-layer Huber-TV problem:
        min_{a_min <= x <= a_max} 0.5 ||A x - b||_2^2 + lam * (J_mu(x) - <p_shift, x>)
    using L-BFGS-B to tight tolerance.
    """
    n = A.shape[1]
    if x0 is None:
        x0 = np.full(n, 0.5 * (a_min + a_max), dtype=np.float64)
    if p_shift is None:
        p_shift = np.zeros(n, dtype=np.float64)

    def fun_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        r = A @ x - b
        j_val, j_grad = huber_tv_value_and_grad(x, mu=mu)
        f_val = 0.5 * float(np.dot(r, r)) + lam * (j_val - float(np.dot(p_shift, x)))
        grad = A.T @ r + lam * (j_grad - p_shift)
        return f_val, grad

    bounds = [(a_min, a_max)] * n
    res = minimize(
        fun_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 600},
    )
    return res.x


def illinois_log_lambda_morozov(
    A: np.ndarray,
    b: np.ndarray,
    target_res: float,
    a_min: float,
    a_max: float,
    mu: float = 1e-2,
    log_lam_lo: float = -10.0,
    log_lam_hi: float = 4.0,
    tol_rel: float = 1e-3,
    max_iter: int = 25,
) -> Tuple[float, np.ndarray, int]:
    """
    Illinois (modified regula falsi) root-finding in log(lambda) for Morozov's
    discrepancy equation:
        g(log_lam) = ||A x(exp(log_lam)) - b||_2 - target_res = 0.
    """
    cache: Dict[float, Tuple[float, np.ndarray]] = {}
    last_x = np.full(A.shape[1], 0.5 * (a_min + a_max), dtype=np.float64)

    def eval_g(log_l: float) -> Tuple[float, np.ndarray]:
        nonlocal last_x
        if log_l in cache:
            return cache[log_l]
        x = solve_1d_box_huber_tv(A, b, math.exp(log_l), a_min, a_max, mu=mu, x0=last_x)
        last_x = x
        res_norm = float(linalg.norm(A @ x - b))
        g_val = res_norm - target_res
        cache[log_l] = (g_val, x)
        return g_val, x

    a_pt, b_pt = log_lam_lo, log_lam_hi
    fa, xa = eval_g(a_pt)
    fb, xb = eval_g(b_pt)

    # If bracket endpoints already satisfy or target is outside range, clamp cleanly
    if fa >= 0.0:
        return math.exp(a_pt), xa, 1
    if fb <= 0.0:
        return math.exp(b_pt), xb, 1

    side = 0
    iters = 0
    c_pt = 0.5 * (a_pt + b_pt)
    xc = xa

    for it in range(1, max_iter + 1):
        iters = it
        if abs(fb - fa) < 1e-15:
            c_pt = 0.5 * (a_pt + b_pt)
        else:
            c_pt = (a_pt * fb - b_pt * fa) / (fb - fa)
            # Safeguard against sticking to endpoints
            margin = 0.05 * (b_pt - a_pt)
            if c_pt <= a_pt + margin or c_pt >= b_pt - margin:
                c_pt = 0.5 * (a_pt + b_pt)

        fc, xc = eval_g(c_pt)
        if abs(fc) <= tol_rel * max(target_res, 1e-12) or abs(b_pt - a_pt) < 1e-4:
            return math.exp(c_pt), xc, iters

        if fc * fb > 0:
            b_pt, fb = c_pt, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a_pt, fa = c_pt, fc
            if side == 1:
                fb *= 0.5
            side = 1

    return math.exp(c_pt), xc, iters


@dataclass
class BregmanResult:
    x1: np.ndarray
    x2: np.ndarray
    lam1: float
    illinois_iters: int
    nu1: np.ndarray
    p1: np.ndarray
    bregman_dist: float
    bregman_dist_naive: float
    active_count: int
    step_diff_norm: float
    kkt_violation: float


def bregman_debias_1d_v4(
    A: np.ndarray,
    b: np.ndarray,
    noise_level: float,
    a_min: float = 0.5,
    a_max: float = 3.0,
    tau: float = 1.05,
    mu: float = 1e-2,
    lam2_factor: float = 1.0,
) -> BregmanResult:
    """
    v4.1 Two-stage Penalty-Form Bregman Debiasing:
    - Stage 1: Find lambda_1 via log-lambda Illinois Morozov search on
        min_{a_min <= x <= a_max} 0.5||Ax - b||^2 + lam1 * J_mu(x).
    - Normal-cone extraction: Compute exact active-set multiplier
        nu^(1) = -(A^T(A x^(1) - b) + lam1 * grad J_mu(x^(1))) in N_C(x^(1))
      and valid subgradient
        p^(1) = -(1/lam1) * (A^T(A x^(1) - b) + nu^(1)) = grad J_mu(x^(1)).
    - Stage 2 (penalty form, NOT fixed Morozov ball):
        x^(2) = argmin_{a_min <= x <= a_max} 0.5||Ax - b||^2 + lam2 * D_J^{p^(1)}(x, x^(1)).
    Guarantees x^(2) != x^(1) and D_J^{p^(1)}(x^(2), x^(1)) >= 0.
    """
    target_res = tau * noise_level
    lam1, x1, ill_iters = illinois_log_lambda_morozov(
        A, b, target_res=target_res, a_min=a_min, a_max=a_max, mu=mu
    )

    # Stage 1 optimality and explicit normal-cone multiplier nu^(1)
    r1 = A @ x1 - b
    grad_data1 = A.T @ r1
    j1_val, grad_j1 = huber_tv_value_and_grad(x1, mu=mu)
    nu1 = -(grad_data1 + lam1 * grad_j1)

    # Verify KKT normal cone sign conditions on active/inactive indices
    tol_act = 1e-6
    at_lo = x1 <= a_min + tol_act
    at_hi = x1 >= a_max - tol_act
    interior = ~(at_lo | at_hi)
    # In N_C(x): nu_i <= 0 at lower bound, nu_i >= 0 at upper bound, nu_i == 0 in interior
    kkt_viol = max(
        float(np.max(np.abs(nu1[interior]))) if np.any(interior) else 0.0,
        float(np.max(np.maximum(nu1[at_lo], 0.0))) if np.any(at_lo) else 0.0,
        float(np.max(np.maximum(-nu1[at_hi], 0.0))) if np.any(at_hi) else 0.0,
    )
    active_count = int(np.sum(at_lo | at_hi))

    # Valid subgradient after deducting normal-cone multiplier nu^(1)
    p1 = -(grad_data1 + nu1) / lam1
    # Naive subgradient (v3 bug: omits nu^(1))
    p1_naive = -grad_data1 / lam1

    # Stage 2: Penalty-form Bregman debiasing
    lam2 = lam2_factor * lam1
    x2 = solve_1d_box_huber_tv(
        A, b, lam=lam2, a_min=a_min, a_max=a_max, mu=mu, p_shift=p1, x0=x1
    )

    j2_val, _ = huber_tv_value_and_grad(x2, mu=mu)
    bregman_dist = float(j2_val - j1_val - np.dot(p1, x2 - x1))
    bregman_dist_naive = float(j2_val - j1_val - np.dot(p1_naive, x2 - x1))
    step_diff_norm = float(linalg.norm(x2 - x1))

    return BregmanResult(
        x1=x1,
        x2=x2,
        lam1=lam1,
        illinois_iters=ill_iters,
        nu1=nu1,
        p1=p1,
        bregman_dist=bregman_dist,
        bregman_dist_naive=bregman_dist_naive,
        active_count=active_count,
        step_diff_norm=step_diff_norm,
        kkt_violation=kkt_viol,
    )


# =============================================================================
# Module 4A: Banded Base + Rank-K Woodbury Solver & SOC-IPM Driver
# =============================================================================

def solve_banded_woodbury_soc(
    B_upper_banded: np.ndarray,
    U: np.ndarray,
    C_diag: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """
    O(n) exact solver for SOC-IPM normal equations:
        (B + U diag(C_diag) U^T) x = rhs,
    where B is symmetric positive definite banded (upper banded storage,
    shape (bw+1, n)), U has shape (n, K), and C_diag > 0 has shape (K,).

    Uses scipy.linalg.cholesky_banded + Sherman-Morrison-Woodbury identity:
        x = B^{-1} rhs - B^{-1} U (C^{-1} + U^T B^{-1} U)^{-1} U^T B^{-1} rhs.
    """
    cb = linalg.cholesky_banded(B_upper_banded, lower=False)
    z = linalg.cho_solve_banded((cb, False), rhs)
    if U.shape[1] == 0:
        return z
    Y = linalg.cho_solve_banded((cb, False), U)  # (n, K)
    S = np.diag(1.0 / C_diag) + U.T @ Y          # (K, K) SPD
    w = linalg.solve(S, U.T @ z, assume_a="pos")
    return z - Y @ w


def banded_to_dense(B_upper_banded: np.ndarray) -> np.ndarray:
    """Convert SciPy upper-banded symmetric matrix (bw+1, n) to dense (n, n)."""
    bw_p1, n = B_upper_banded.shape
    bw = bw_p1 - 1
    M = np.zeros((n, n), dtype=np.float64)
    for k in range(bw + 1):
        d = bw - k
        vals = B_upper_banded[k, d:]
        idx = np.arange(n - d)
        M[idx, idx + d] = vals
        if d > 0:
            M[idx + d, idx] = vals
    return M


def build_tridiag_upper_banded(diag: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Pack symmetric tridiagonal matrix into SciPy upper-banded format (2, n)."""
    n = len(diag)
    ab = np.zeros((2, n), dtype=np.float64)
    ab[0, 1:] = off
    ab[1, :] = diag
    return ab


def soc_ipm_banded_woodbury(
    H_diag: np.ndarray,
    H_off: np.ndarray,
    c_vec: np.ndarray,
    A_blocks: List[np.ndarray],
    b_blocks: List[np.ndarray],
    taus: List[float],
    tol: float = 1e-10,
    max_iter: int = 40,
) -> Dict[str, object]:
    """Primal-dual SOC-IPM using O(n) Banded + Rank-K Woodbury normal solves."""
    n = len(H_diag)
    K = len(A_blocks)

    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for k in range(K):
        num += A_blocks[k] * b_blocks[k]
        den += A_blocks[k] ** 2
    x = num / np.maximum(den, 1e-12)

    for k in range(K):
        if linalg.norm(A_blocks[k] * x - b_blocks[k]) >= taus[k]:
            raise ValueError(f"Initial point infeasible for SOC block {k}.")

    s_slack = np.array([
        0.5 * (taus[k] ** 2 - float(np.dot(A_blocks[k] * x - b_blocks[k], A_blocks[k] * x - b_blocks[k])))
        for k in range(K)
    ], dtype=np.float64)
    lam = np.ones(K, dtype=np.float64)

    t0 = time.perf_counter()
    kkt_res = np.inf
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        Hx = H_diag * x
        Hx[:-1] += H_off * x[1:]
        Hx[1:] += H_off * x[:-1]

        grad_x = Hx + c_vec
        U = np.zeros((n, K), dtype=np.float64)
        base_diag_add = np.zeros(n, dtype=np.float64)

        for k in range(K):
            r_k = A_blocks[k] * x - b_blocks[k]
            g_k = A_blocks[k] * r_k
            grad_x = grad_x + lam[k] * g_k
            U[:, k] = g_k
            base_diag_add += lam[k] * (A_blocks[k] ** 2)

        comp = s_slack * lam
        mu_gap = float(np.mean(comp))
        primal_feas = max(0.0, float(np.max(-s_slack)))
        kkt_res = max(float(linalg.norm(grad_x, ord=np.inf)), mu_gap, primal_feas)
        if kkt_res < tol:
            break

        sigma = 0.1 if mu_gap > 1e-4 else 0.02
        mu_target = sigma * mu_gap

        C_diag = lam / s_slack
        rhs = -grad_x.copy()
        for k in range(K):
            rhs -= ((mu_target - lam[k] * s_slack[k]) / s_slack[k]) * U[:, k]

        B_ub = build_tridiag_upper_banded(H_diag + base_diag_add, H_off)
        dx = solve_banded_woodbury_soc(B_ub, U, C_diag, rhs)

        dlam = np.array([
            (mu_target - lam[k] * s_slack[k] + lam[k] * float(np.dot(U[:, k], dx))) / s_slack[k]
            for k in range(K)
        ], dtype=np.float64)

        alpha = 1.0
        for k in range(K):
            if dlam[k] < 0:
                alpha = min(alpha, -0.99 * lam[k] / dlam[k])
        while alpha > 1e-12:
            x_new = x + alpha * dx
            s_new = np.array([
                0.5 * (taus[k] ** 2 - float(np.dot(A_blocks[k] * x_new - b_blocks[k], A_blocks[k] * x_new - b_blocks[k])))
                for k in range(K)
            ], dtype=np.float64)
            if np.all(s_new > 0.0):
                break
            alpha *= 0.5

        x = x + alpha * dx
        lam = lam + alpha * dlam
        s_slack = np.array([
            0.5 * (taus[k] ** 2 - float(np.dot(A_blocks[k] * x - b_blocks[k], A_blocks[k] * x - b_blocks[k])))
            for k in range(K)
        ], dtype=np.float64)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "x": x,
        "lam": lam,
        "iters": iters,
        "kkt_res": float(kkt_res),
        "elapsed_ms": elapsed_ms,
        "converged": bool(kkt_res < tol),
    }


def solve_1d_neumann_aq(
    a_val: float, q_val: float, f_vec: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Solve -(a u'') + q u = f on [0, 1] with homogeneous Neumann BCs."""
    n = len(x)
    h = 1.0 / n
    inv_h2 = 1.0 / (h * h)
    diag = np.full(n, 2.0 * a_val * inv_h2 + q_val, dtype=np.float64)
    diag[0] = a_val * inv_h2 + q_val
    diag[-1] = a_val * inv_h2 + q_val
    off = np.full(n - 1, -a_val * inv_h2, dtype=np.float64)
    ab = build_tridiag_upper_banded(diag, off)
    cb = linalg.cholesky_banded(ab, lower=False)
    return linalg.cho_solve_banded((cb, False), f_vec)


def diagnose_aq_identifiability(
    u: np.ndarray,
    x: np.ndarray,
    n_modes_a: int = 1,
    n_modes_q: int = 1,
    sigma_tol: float = 1e-3,
    cond_tol: float = 1e3,
    cos_angle_tol: float = 1.0 - 1e-4,
) -> Dict[str, object]:
    """Pre-inversion joint (a, q) identifiability diagnostic via SVD and principal angle."""
    n = len(x)
    h = 1.0 / n
    inv_h2 = 1.0 / (h * h)

    def apply_div_a_grad(psi: np.ndarray) -> np.ndarray:
        psi_face = 0.5 * (psi[:-1] + psi[1:])
        flux = psi_face * (u[1:] - u[:-1]) * inv_h2
        out = np.zeros(n, dtype=np.float64)
        out[0] = -flux[0]
        out[1:-1] = flux[:-1] - flux[1:]
        out[-1] = flux[-1]
        return out

    Ja = np.column_stack([apply_div_a_grad(np.cos(m * np.pi * x)) for m in range(n_modes_a)])
    Jq = np.column_stack([np.cos(m * np.pi * x) * u for m in range(n_modes_q)])

    Ja_norm = Ja / np.maximum(linalg.norm(Ja, axis=0, keepdims=True), 1e-15)
    Jq_norm = Jq / np.maximum(linalg.norm(Jq, axis=0, keepdims=True), 1e-15)
    J_joint = np.hstack([Ja_norm, Jq_norm])

    _, s_joint, _ = linalg.svd(J_joint, full_matrices=False)
    sigma_min = float(s_joint[-1])
    cond_num = float(s_joint[0] / max(sigma_min, 1e-16))

    Qa, _ = linalg.qr(Ja_norm, mode="economic")
    Qq, _ = linalg.qr(Jq_norm, mode="economic")
    cos_theta_min = float(np.clip(linalg.svdvals(Qa.T @ Qq)[0], 0.0, 1.0))
    theta_min_deg = float(np.degrees(np.arccos(cos_theta_min)))

    J_const = np.column_stack([Ja[:, 0], Jq[:, 0]])
    _, _, Vt_c = linalg.svd(J_const, full_matrices=False)
    v_null = Vt_c[-1, :]
    null_ratio_dq_da = float(v_null[1] / v_null[0]) if abs(v_null[0]) > 1e-12 else float("inf")

    unidentifiable = (sigma_min < sigma_tol) or (cond_num > cond_tol) or (cos_theta_min > cos_angle_tol)
    return {
        "identifiable": not unidentifiable,
        "status": "ALARM_UNIDENTIFIABLE" if unidentifiable else "IDENTIFIABLE",
        "sigma_min": sigma_min,
        "cond_num": cond_num,
        "cos_theta_min": cos_theta_min,
        "theta_min_deg": theta_min_deg,
        "null_ratio_dq_da": null_ratio_dq_da,
    }
