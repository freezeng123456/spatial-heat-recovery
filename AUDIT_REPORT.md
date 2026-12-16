# Code & Mathematical Proof Audit — `spatial-heat-recovery`

**Audit Date:** 2026-12-13  
**Target Journals Assessed:** *Inverse Problems* / SISC / JCP  
**Overall Verdict:** **1D Theory Note Only — NOT JCP/SISC Ready (Apples-to-Oranges Baseline & Strictly 1D Proof)**

## 1. Automated Integrity & Verification Checks
- `shasum -a 256 -c RESEARCH.sha256`: **PASS**
- Python syntax (`py_compile`, 40 files): **PASS**
- `python3 verify_results.py`: **PASS** — all 48 rows matched 864 recorded predictions (`scalar` max error `7.41e-5` in 6.53 ms; `project` max error `8.60e-7` in 86.53 ms).

## 2. Mathematical Proof Audit (`outputs/Renewal/fixed-path.md`)
- **Strengths:** For a 1D conservative zero-reaction finite-volume path with step-function source $u_j = \frac{2}{\sqrt{N}}\mathbf{1}_{j\le N/4}$, the prefix-flux reformulation $C_i h_i = Z_i$ and the cancellation identity (5) yield a clean mesh-independent linear stability bound $|P(a)-P(\tilde a)| \le C\|x-\tilde x\|_2$.
- **Key Gaps & Fatal JCP/SISC Bottlenecks:**
  1. **Strictly 1D Proof Mechanism:** The entire argument relies on 1D cumulative prefix sums $Z_i = \sum_{j \le i}(u_j - x_j)$, 1D monotonicity $Dp(t) \ge 0$, and scalar face ratios $Z_i / h_i$. None of these tools extend to 2D/3D heterogeneous diffusion.
  2. **Apples-to-Oranges Comparison:** Comparing 1 full spatial field (2,048 measurements + QP projection + 79 complex/real local solves, 86.53 ms) against 22 scalar readings (6.53 ms) is fundamentally asymmetric in both information and compute.

## 3. Code & Numerical Experiment Audit (`work/replication/path_bench/methods.py`)
- **Code Bug 1 (Unchecked Clarabel Solver Status):** In `project(u, x)` (lines 76–77), `result = clarabel.DefaultSolver(...).solve()` is immediately followed by `v = np.asarray(result.x[:n])/math.sqrt(n)` without verifying `result.status` or `result.x is not None`. If Clarabel terminates with `MaxIterations` or `NumericalError`, this either crashes or silently uses an infeasible vector.
  *Recommended fix (requires re-freezing `RESEARCH.sha256` if applied):*
  ```python
  if result.x is None or str(result.status) not in ("Solved", "AlmostSolved"):
      raise RuntimeError(f"Clarabel projection failed: status={result.status}")
  ```
- **Code Bug 2 (Ignored `v` Argument in `noise_vector`):** When `mode == 'state'`, `noise_vector(u, v, mode)` overwrites `v` with a single hard-coded checkerboard vector `r[::2] = -1` plus `0.5*u`, ignoring the caller's `v`.
- **Fixed Quadrature:** `local_heat()` hard-codes a 79-point parabolic contour (`v = 1 + 1j*np.arange(79)/12.`) without adaptive error estimation.

## 4. Actionable Recommendations
1. Fix the Clarabel status guard and test across diverse spatial noise distributions (not a single checkerboard vector).
2. Compare against standard 1D/2D regularized PDE-constrained inverse solvers (e.g., Cen & Zhou `arXiv:2308.03433`) under matched measurement budgets; otherwise merge the 1D result as one section into a broader *Inverse Problems* paper.
