# 05 `spatial-heat-recovery` v5.1 实测报告

## 运行环境
- 独立虚拟环境：`$GEMINI_WORKSPACE_DIR/v5_venv`（Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1）
- 单线程 BLAS 约束下运行，总耗时：`0.036 s`（实测数据见 `results.json`）

## 红队测试（`red_team_v5`）
- **带状（$b = 4 \le 8$）+ Rank-4 Woodbury 迭代精化求解（$n = 1024$，$C = [10^2, 10^3, 10^4, 10^5]$）**：
  - 经 2 步迭代精化，实测相对残差 `rel_res = 6.77e-11`（在条件数约 $10^7$ 的双精度病态系统下低于 $10^{-10}$），耗时 `0.604 ms`。

## 反演与优化基准（`benchmarks`）
| 算例 | 实测指标 | 迭代次数 / 耗时 |
| :--- | :---: | :---: |
| `1d_adjoint_ols_20db`（1D 伴随 OLS，20 dB 噪声） | `rel_a = 0.5992` | `18` 步，`27.11 ms` |
| `1d_homotopy_ssn`（$\mu$-同伦半光滑牛顿 Huber-TV） | `rel_err = 0.0144` | `11` 次总 SSN 迭代 |
| `2d_petrov_galerkin_20db`（2D Petrov-Galerkin 弱形式，20 dB 噪声） | `rel_a = 0.0984`（`< 0.12`） | — |
