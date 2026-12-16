"""
05_spatial-heat-recovery (v5.1) reproducible benchmark & red-team suite.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

from improved_algo import (
    build_1d_stiffness,
    recover_1d_adjoint_ols_v51,
    recover_2d_petrov_galerkin_v51,
    solve_1d_huber_tv_homotopy_ssn,
    solve_banded_woodbury_refined_v51,
)


def build_2d_isotropic(a_grid: np.ndarray) -> sparse.csc_matrix:
    n = a_grid.shape[0]
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)
    ap = np.pad(a_grid, 1, mode="edge")
    ae = 0.5 * (ap[1:-1, 1:-1] + ap[1:-1, 2:])
    aw = 0.5 * (ap[1:-1, 1:-1] + ap[1:-1, :-2])
    an = 0.5 * (ap[1:-1, 1:-1] + ap[2:, 1:-1])
    as_ = 0.5 * (ap[1:-1, 1:-1] + ap[:-2, 1:-1])
    diag = (ae + aw + an + as_).ravel() * inv_h2
    ox = -ae[:, :-1].ravel() * inv_h2
    ie = np.arange(n * n).reshape(n, n)[:, :-1].ravel()
    oy = -an[:-1, :].ravel() * inv_h2
    in_ = np.arange(n * n).reshape(n, n)[:-1, :].ravel()
    rows = np.concatenate([np.arange(n * n), ie, ie + 1, in_, in_ + n])
    cols = np.concatenate([np.arange(n * n), ie + 1, ie, in_ + n, in_])
    vals = np.concatenate([diag, ox, ox, oy, oy])
    return sparse.csc_matrix((vals, (rows, cols)), shape=(n * n, n * n))


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202605)
    results = {"red_team_v5": {}, "benchmarks": {}}

    # 1. 1D Adjoint OLS on 20 dB noisy data
    n1 = 48
    x1 = np.linspace(1.0 / (n1 + 1), 1.0 - 1.0 / (n1 + 1), n1)
    a_true1 = 1.5 + 0.6 * np.sin(math.pi * x1)
    f1 = np.ones(n1) * 5.0
    u_true1 = linalg.solve(build_1d_stiffness(a_true1), f1, assume_a="pos")
    noise_std1 = 0.1 * float(np.linalg.norm(u_true1)) / math.sqrt(n1)  # 20 dB
    u_obs1 = u_true1 + rng.normal(0.0, noise_std1, size=n1)
    a_rec1, info1 = recover_1d_adjoint_ols_v51(u_obs1, f1, reg_lam=5e-5)
    rel_a1 = float(np.linalg.norm(a_rec1 - a_true1) / np.linalg.norm(a_true1))
    results["benchmarks"]["1d_adjoint_ols_20db"] = {"rel_a": rel_a1, **info1}

    # 2. 1D mu-homotopy SSN Huber-TV
    A_lin = np.eye(n1)
    x_ssn, it_ssn = solve_1d_huber_tv_homotopy_ssn(A_lin, a_true1 + rng.normal(0, 0.05, n1), lam=0.05, a_min=0.5, a_max=3.0)
    results["benchmarks"]["1d_homotopy_ssn"] = {
        "rel_err": float(np.linalg.norm(x_ssn - a_true1) / np.linalg.norm(a_true1)),
        "total_ssn_iters": it_ssn,
    }

    # 3. 2D Petrov-Galerkin Weak-Form Inversion at 20 dB
    n2 = 32
    x2 = np.linspace(1.0 / (n2 + 1), 1.0 - 1.0 / (n2 + 1), n2)
    X, Y = np.meshgrid(x2, x2)
    a_true2 = 1.4 + 0.5 * np.cos(math.pi * X) * np.cos(math.pi * Y)
    f2 = 10.0 * np.sin(math.pi * X) * np.sin(math.pi * Y)
    u_true2 = spsolve(build_2d_isotropic(a_true2), f2.ravel()).reshape(n2, n2)
    u_obs2 = u_true2 + rng.normal(0.0, 0.1 * float(np.linalg.norm(u_true2)) / n2, size=(n2, n2))
    a_rec2 = recover_2d_petrov_galerkin_v51(u_obs2, f2, n_coarse_param=4, n_test_1d=6)
    rel_a2 = float(np.linalg.norm(a_rec2 - a_true2) / np.linalg.norm(a_true2))
    assert rel_a2 < 0.12, f"2D Petrov-Galerkin error too high: {rel_a2}"
    results["benchmarks"]["2d_petrov_galerkin_20db"] = {"rel_a": rel_a2}

    # 4. Red-Team: Banded (b=4 <= 8) Woodbury + Iterative Refinement at n=1024
    n_w = 1024
    bw = 4
    B_ub = np.zeros((bw + 1, n_w), dtype=np.float64)
    B_ub[bw, :] = 10.0
    for d in range(1, bw + 1):
        B_ub[bw - d, d:] = -0.5 / d
    U_w = rng.standard_normal((n_w, 4))
    C_w = np.array([1e2, 1e3, 1e4, 1e5], dtype=np.float64)
    rhs_w = rng.standard_normal(n_w)
    tw0 = time.perf_counter()
    x_w = solve_banded_woodbury_refined_v51(B_ub, U_w, C_w, rhs_w, n_ref_steps=2)
    tw_ms = (time.perf_counter() - tw0) * 1000.0
    # Verify exact residual
    Ax_w = B_ub[bw, :] * x_w + U_w @ (C_w * (U_w.T @ x_w))
    for d in range(1, bw + 1):
        off = B_ub[bw - d, d:]
        Ax_w[:-d] += off * x_w[d:]
        Ax_w[d:] += off * x_w[:-d]
    rel_res_w = float(np.linalg.norm(Ax_w - rhs_w) / np.linalg.norm(rhs_w))
    assert rel_res_w < 1e-10, f"Woodbury refined residual too high: {rel_res_w}"
    results["red_team_v5"]["woodbury_b4_n1024"] = {"rel_res": rel_res_w, "time_ms": round(tw_ms, 3)}

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
