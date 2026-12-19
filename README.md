# Recovering a heat response from spatial observations

Consider the heat returned to a fixed left-quarter sensor on an insulated unit interval at time 0.08. The experiment varies the number of cells while keeping the physical sensor and source fixed. Face conductivities are unknown and lie in [0.3, 3].

## Cell averages at one shift

The [flux-envelope study](flux_envelope/README.md) treats a fixed source and sensor with noisy cell averages of the normalized shifted field. It includes the [algorithm and proofs (PDF)](flux_envelope/flux_envelope_recovery.pdf), [earlier stability and lower-bound analysis (PDF)](flux_envelope/audit/heat_novelty_theory.pdf), and reproducible code and tables. Both manuscripts are research drafts in Chinese.

In 1,280 held-out synthetic cases, the corrected envelope and the flux LP had mean absolute relative heat errors of 0.3515% and 0.3658%, respectively. The LP was better for globally saturated materials and regularized nonlinear least squares was better for the near-boundary group. The study times recovery and heat evaluation after observing the data. The mesh comparison below includes acquisition and uses a different noise model.

## What spatial data can change

For a conservative path, the [projection argument](outputs/Renewal/fixed-path.md) proposes a mesh-independent error bound proportional to the Euclidean error in one spatial solution at a real shift. A separate [scalar obstruction](outputs/Renewal/path-scalar-gap.md) concerns a record of scalar readings with arbitrary bounded errors. When the reaction is also unknown, the [extension](outputs/Renewal/reaction.md) proposes a stopping rule with a finite mesh-independent number of shifts. A useful numerical bound on that count is open.

## A controlled mesh comparison

The table shows the maximum observed heat error over three fields under the state-noise model at 2,048 cells. Times are median warm wall times for prediction, including data acquisition.

| Method | Returned numbers | Maximum error | Time |
|---|---:|---:|---:|
| Scalar rule at 22 shifts | 22 | 7.41 × 10⁻⁵ | 6.53 ms |
| Projected field at one shift | 2,048 | 8.60 × 10⁻⁷ | 86.53 ms |

Projection reduced error here and cost more time. It used one real and 78 complex local solves in addition to the measurement. The scalar comparator was developed for a broader spectral class. The reference is the discrete heat response on each grid. [Correlated residual errors](work/replication/path_shared_residual.md) can change the information available to a scalar estimator.

[Benchmark report](outputs/Renewal/path-results.md) · [Protocol](work/replication/path_bench/LOCK.md) · [Solver](work/replication/path_bench/methods.py) · [Reference](work/replication/path_reference/proof.md) · [Raw records](work/replication/path_bench/raw) · [Summary](work/replication/path_bench/summary.csv)

## Reproduce the tables

```sh
python3 verify_results.py
```

The read-only check uses the Python 3.9+ standard library to validate selected frozen hashes and recompute errors and warm times from 864 predictions. Run the numerical programs only in a separate copy with NumPy, SciPy, Clarabel, mpmath and python-flint. The [saved-seed notes](work/replication/path_bench/SAVED_SEED.md) document the original restart. Preserve raw/seed.json in the fresh destination and run run_saved_seed.py followed by analyze.py from work/replication/path_bench. Local machine prefixes in two archived startup logs have been removed.

AI-assisted research draft, 13 December 2026. The information bounds are proposed mathematical results. Internal numerical and proof checks do not establish external peer review or publication priority.
