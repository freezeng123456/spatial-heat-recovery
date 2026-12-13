# What changes when a heat solver returns the spatial field?

**The fixed-domain experiment separates three questions.** A full solution at one real shift gives mesh-independent stability for a conservative path. Directly dividing noisy adjacent differences can still fail. A bounded reaction term can make two complete solutions insufficient, even in exact arithmetic.

Every method predicts \(u^\top e^{-TA}u\) with the **same** left-quarter indicator u of unit norm, time \(T=0.08\) and insulated ends on \([0,1]\). A face coefficient lies between 0.3 and 3. Cell count changes discretization, with source, sensor and physical interval held fixed. The primary test has no reaction term. Its reference is the exact discrete heat value at each mesh. The test does not attribute discretization error to a reconstruction algorithm.

## Information limits

| Readout | Consequence for this scalar target |
|---|---|
| One exact vector at \(s=1/T\) | Prefix sums recover every conductivity. No second shift is needed. |
| One vector with Euclidean error at most \(\delta\) | Project the state onto the [convex feasibility constraints](fixed-path.md). The scalar error is at most \(C\delta\), uniformly over meshes and admissible fields. |
| One vector with normalized residual at most \(\delta\) | A [clipped flux ratio](fixed-path.md#when-the-error-is-measured-by-the-linear-system-residual) also attains \(C\delta\), without the projection. |
| Two vectors at \(1/T,2/T\) | The [two-vector determinant](../../work/replication/path_cost_audit.md) can vanish on an exact homogeneous conservative path. This defeats that formula. The one-vector recovery theorem remains valid. |
| All positive scalar readings | No mesh-independent \(C\delta\) bound is possible, even with access to the entire positive axis. See the [sensitivity obstruction](path-scalar-gap.md). |
| Same two vector shifts with known bounded reaction | [Matched inputs](../../work/replication/killing_path.md) can give exactly the same two vectors and a heat gap above \(9\cdot10^{-6}\). |

For fixed \(T,a_-,a_+\), let \(E_\delta\) be the supremum over meshes of the best possible absolute error for the whole scalar record. Write \(L=\log(1/\delta)\) and \(\ell=\log L\). For \(0<a_-<a_+\), the [upper proof](../../work/replication/log_gap_upper.md) and the [two-layer lower proof](../../work/replication/two_layer.md) with its [uniform refinement](../../work/replication/two_layer_audit.md) give
\[
 \log(E_\delta/\delta)
 =\frac{4}{\pi^2 T a_-}\big(\ell^2-2\ell\log\ell\big)+O(\ell).
\]
The [upper audit](../../work/replication/fixed_upper_audit.md) and [second-order audit](../../work/replication/second_order_audit.md) cover the moving background and the logarithmic correction. The adversary can use one fixed record before the algorithm randomizes. Both terms hold for worst expected absolute loss. The mesh supremum precedes the small-noise limit. No practical noise threshold follows. In particular the fixed-domain scalar error lies far below the [unrestricted spectral class](mass.md) asymptotically. The [fresh critic](../../work/replication/fresh_scalar_critique.md) checked the latter theorem, including its randomized fixed-record lower bound, and identified the importance of the fixed-domain eigenvalue count. The earlier full-vector-output lower bound addresses a different target.

## Frozen test

The [protocol](../../work/replication/path_bench/LOCK.md) and [hashes](../../work/replication/path_bench/FROZEN.sha256) preceded access to three independent [conductivity fields](../../work/replication/path_holdout/cases.py). The cases have jump layers including a thin resistive band, rapidly varying graded layers, and a smooth control. Each method saw data from the same tridiagonal instrument. The scalar method used the previously frozen [independent 22-shift rule](mass-results.md), including its original coefficients. It was designed for arbitrary probability spectra. Even the known stationary mode contributes about \(-5.42\cdot10^{-5}\) to its signed approximation bias here. This comparison does not establish a lower bound on the performance of path-specific scalar algorithms.

A module import collided before field generation. A first restart stopped at the existing seed directory. The [saved-seed runner](../../work/replication/path_bench/run_saved_seed.py) used the original seed 316902414139161 and corrected the import order. No trial or field was discarded. The original protocol, hashes, startup logs and both restarts are preserved.

Inputs had a budget of \(3\cdot10^{-6}\). For residual errors, every solve on a field used the same added normalized right-hand side, of Euclidean norm \(2.4\cdot10^{-6}\). For state errors each returned vector instead received the same perturbation containing an alternating component and a source-aligned component. The scalar data use its inner product with u. The resulting scalar errors are correlated across frequencies. Each table entry below is the largest absolute heat error over the three fields and six calls. Values are rounded to three significant digits.

| Model | Cells | Scalar, 22 reads | One clipped | Two clipped | One projected |
|---|---:|---:|---:|---:|---:|
| Residual | 32 | 5.84e−5 | 1.11e−6 | 1.22e−6 | 1.11e−6 |
| | 128 | 7.95e−5 | 1.08e−6 | 1.22e−6 | 1.08e−6 |
| | 512 | 7.15e−5 | 1.08e−6 | 1.22e−6 | 1.08e−6 |
| | 2,048 | 7.36e−5 | 1.08e−6 | 1.22e−6 | 1.08e−6 |
| State | 32 | 5.89e−5 | 8.16e−7 | 2.05e−7 | 8.16e−7 |
| | 128 | 8.00e−5 | 8.89e−7 | 2.02e−7 | 8.37e−7 |
| | 512 | 7.20e−5 | 1.86e−6 | 2.19e−6 | 8.55e−7 |
| | 2,048 | 7.41e−5 | 3.31e−5 | 2.37e−5 | 8.60e−7 |

On the finest mesh the maximum mean absolute conductivity error in the state test reached 0.107 for one clipped ratio, 0.155 for two, and 0.0569 with projection. The projected response stayed accurate even when the coefficients were inaccurate. With no deliberate perturbation, the maximum scalar error over all grids was \(7.90\cdot10^{-5}\) or less. The three vector reconstructions stayed below \(6.60\cdot10^{-12}\). See [all per-field results](../../work/replication/path_bench/summary.csv).

The [independent audit](../../work/replication/path_cost_audit.md) gives a stronger failure than the finite test alone. On a homogeneous path the same shape of state noise, with norm tending to zero but more slowly than \(1/N\), drives both clipped algorithms toward the lower conductivity bound. Their limiting heat errors exceed 0.1357. The projection is doing substantive work.

## Time, queries and certification

Each entry uses five warm repetitions on each field. Median milliseconds over those 15 calls on 2,048 cells are shown as wall / CPU for the residual experiment. Prediction includes obtaining the data, including corrections. A separate validation solve checks consistency with the fitted state. First-call wall time is the median over three fields.

| Rule | Returned numbers | Real instrument solves | Read ms | Prediction ms | First ms | Validation ms |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 22 | 24 | 6.76 / 6.72 | 6.79 / 6.74 | 9.04 | — |
| One clipped | 2,048 | 1 | 0.38 / 0.38 | 13.19 / 13.05 | 10.85 | 0.25 / 0.25 |
| Two clipped | 4,096 | 2 | 0.63 / 0.63 | 12.69 / 12.68 | 14.43 | 0.24 / 0.24 |
| One projected | 2,048 | 1 | 0.34 / 0.35 | 78.28 / 77.51 | 89.26 | 0.23 / 0.23 |

Each vector method constructed its own path and used **one real and 78 complex local solves** for heat evaluation. The input oracle supplied only real solves. The scalar rule performed no fitted solves. The vector methods saved instrument queries and returned many more numbers. They were slower on this grid. Attained output errors differ, so no equal-accuracy speedup follows.

Across 864 timed predictions the instrument performed 5,724 real solves, including 108 corrections on the scalar method's smallest shift. The three vector methods together used 648 additional real and 50,544 complex fitted solves, plus 648 separately timed validation solves. The 216 quadratic programs reported success over 2,700 iterations. Validation cost 0.133 s wall and 0.132 s CPU. The [full accounting](../../work/replication/path_cost_audit.md) includes a separate memory run, import costs, instrument construction, and unmeasured preparation work. Peak process memory reached 73.92 MiB cumulatively. Traced Python peaks on the finest layered case ranged from 147 to 163 KiB for the scalar method, 248 to 264 KiB for clipped methods and 1,129 KiB for projection.

Instrument setup across all cases cost 1.82 ms wall and 1.81 ms CPU. The stored scalar rule cost 1.62 ms to load and 106 ms to recertify. Original cold design and certification cost 4.15 and 0.185 seconds wall on a loaded host. That setup is reusable. The independent [128-bit heat reference](../../work/replication/path_reference/proof.md) used 12 real and 336 complex solves with 348 residual checks. It took 2.701 s wall and 1.974 s CPU, including 0.720 s wall for certification. The widest reference enclosure was below \(2.23\cdot10^{-16}\).

A separate [arithmetic replay](../../work/replication/path_cost_checks.log) checked all 864 distinct input readings and 108 fitted states with ball arithmetic. It took 11.31 s wall and 4.98 s CPU. Maximum input bounds were below \(4.97\cdot10^{-7}\) without deliberate noise, \(2.46\cdot10^{-6}\) for residuals and \(2.90\cdot10^{-6}\) for state noise. A small state error need not have a small residual. In the state test the largest relative residual at the smallest scalar shift exceeded \(7\cdot10^4\). The matrix condition number grows quadratically with refinement at fixed shift. These tests certify the input model and compare actual predictions against a certified reference. They do not certify every future floating-point reconstruction. The [separate precision analysis](../../work/replication/variable_precision.md) uses an abstract price for scalar digits and does not represent a spatial solver benchmark.

## Boundary of the conclusion

The [reaction counterexample](../../work/replication/killing_path.md) keeps the interval, same source and scalar target, and the shifts \(1/T,2/T\). A common known potential in \([0,20]\) can hide a change of conductivity in \([1/2,2]\). Exact collisions use a layer potential adjusted to each fine mesh. For the *fixed* sampled continuum coefficients the exact finite vectors differ. Their best common normalized residual is of order \(N^{-2}\), while the heat gap persists. The [independent check](../../work/replication/killing_audit.md) shows precisely this distinction. The example does not rule out other shift choices.
