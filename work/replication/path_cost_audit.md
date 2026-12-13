# Independent audit of the fixed-path heat test

The [frozen protocol](path_bench/LOCK.md) and [implementation](path_bench/methods.py) use the same scalar heat return throughout. All 864 timed predictions completed. All inputs passed the tolerance appropriate to their noise mode. The primary caution is mathematical. **Both raw clipped ratios can converge to the wrong heat value even for the exact shared state perturbation used in the test, while its norm vanishes.** The [projection theorem and residual-only ratio estimate](../../outputs/Renewal/fixed-path.md) survive this challenge. The first part below gives the counterexamples. All computational results concern the discrete model.

## Where two-vector inversion breaks

Let \(B=TA\), \(x=(I+B)^{-1}u\), \(y=(2I+B)^{-1}u\). The second normalized reading is \(2y\). With \(C_i=TN^2a_i\), the correct identity is
\[
 C_i W_i=\sum_{j>i}\big[u_j(y_j-x_j)+x_j y_j\big],\qquad
 W_i=x_{i+1}y_i-x_i y_{i+1}.
\]
It follows by summing \(y_j(Bx)_j-x_j(By)_j\) on the tail. The code includes the source term and divides the second reading by two. The positive tail argument in [the endpoint proof, §6](path_mass.md) applies to faces beyond the source. Inside the source, the numerator can vanish.

In fact take \(N=32\), \(T=2/25\) and constant conductivity \(a\). Exact rational elimination gives
\[
 -0.223< N^3W_1(2/5)<-0.222,\qquad
 0.339< N^3W_1(1/2)<0.340 .
\]
The [check](path_cost_checks.py) uses the unnormalized indicator on the first eight cells and multiplies the corresponding determinant by \(4N^2\). By continuity there is an interior admissible conductivity for which this face gives \(0/0\) on exact readings. The code's zero-denominator fallback sets every such face to 0.3, leaving all nonsingular faces at the true conductivity in exact arithmetic. The resulting heat is strictly larger. Indeed \(D e^{-tB}u\) is strictly positive on every face at positive time by the irreducible positive evolution of the differences. Duhamel's formula then gives a strictly negative derivative of the scalar heat in each conductivity. This is failure of a reconstruction formula. The single-vector conservative flux identity still recovers the true field.

## Refinement counterexample for both clipped algorithms

Use the fixed domain and source in the test, with \(a_i=1\) throughout. Consider ideal exact input solutions with the shared state perturbation from the frozen code. For one-based \(j\), \(m=N/4\), put
\[
 e_j=\frac{\lambda_N}{\sqrt N}\big[(-1)^j+\mathbf1_{j\le m}\big],\qquad
 \lambda_N=0.8\delta_N/\sqrt{1.25}.
\]
Take \(N\) a multiple of eight, so \(\|e\|_2=0.8\delta_N\). Assume bounded \(\delta_N>0\) and \(N\delta_N\to\infty\). This includes the frozen fixed tolerance and sequences decreasing to zero, such as \(N^{-1/2}\). The two normalized readings are \(x+e,2y+e\).

* For the one-vector algorithm, recentering preserves differences and the flux numerator has absolute value \(O(\sqrt N)\) by Cauchy–Schwarz. True differences are \(O(N^{-3/2})\) from the exact flux identity. The alternating perturbation has differences at least \(\lambda_N/\sqrt N\) in magnitude, including at the source edge. After multiplication by \(TN^2\) these dominate the numerator uniformly. All ratios eventually clip to 0.3.
* For the two-vector algorithm, set \(f_j=\sqrt N(y_j-x_j/2)\). The perturbed determinant satisfies
\[
 W_i'=W_i+\frac{e_{i+1} f_i-e_i f_{i+1}}{\sqrt N}.
\]
Both the perturbed tail sum and \(TN^2W_i\) are bounded by Cauchy–Schwarz. To analyze the difference term, the exact centered-cell formula for \(F_{s,j}=\sqrt N[(sI+B)^{-1}u]_j\) is
\[
 F_{s,j}=\frac2s
 \begin{cases}
 1-\dfrac{\sinh((N-m)\kappa_s)}{\sinh(N\kappa_s)\cosh(\kappa_s/2)}
      \cosh((j-1/2)\kappa_s),&j\le m,\\[4pt]
 \dfrac{\sinh(m\kappa_s)}{\sinh(N\kappa_s)\cosh(\kappa_s/2)}
      \cosh((N+1/2-j)\kappa_s),&j>m,
 \end{cases}
 \quad 2(\cosh\kappa_s-1)=s/(TN^2).
\]
Direct substitution verifies the two recurrences and reflecting boundaries, with the hyperbolic addition formula matching the two adjacent cells at the interface. Since \(N\kappa_s\to\sqrt{s/T}\), \(f_j=F_{2,j}-F_{1,j}/2\) converges on each side to a combination of two cosh functions of distinct frequencies and nonzero coefficients. Neither side vanishes identically. Each has only finitely many zeros on its closed subinterval by analyticity. At every fixed interior point away from these zeros and the source edge, for the face approaching that point, \(N|W_i'-W_i|/\lambda_N\to 2|f|>0\). Thus \(TN^2|W_i'|\to\infty\) there and the clipped estimate tends to 0.3. Bounded convergence applied to the piecewise constant face lists gives convergence in mean.

For both algorithms the exact heat on the fitted path differs from that on constant 0.3 by \(o(1)\), by the mean conductivity bound at the end of [fixed-path.md](../../outputs/Renewal/fixed-path.md). The first nonconstant cosine mode alone bounds the limiting absolute error below by
\[
 \liminf |P(\widehat a)-P(1)|\ \ge\ 
 \frac4{\pi^2}\left(e^{-0.3T\pi^2}-e^{-T\pi^2}\right)>0.1357 .
\]
Indeed its unit-diffusion eigenvalue tends to \(\pi^2\), its source weight tends to \(4/\pi^2\), and every mode contributes with the same sign. The claim uses exact heat evaluation to isolate the inverse step. It involves state error only. For these data the high-frequency perturbation has a large system residual. This example does not challenge the residual guarantee or the feasible projection and is independent of any numerical optimizer.

## Access and cost

The path matrix has no killing. Every read solves \((zI+B)v=zu\), with \(z=sT\). Only the instrument uses the true matrix during prediction. The scalar estimator receives \(u^Tv\) only. The other estimators process all coordinates, construct their own matrices, and evaluate the same heat. True-edge comparisons, reference calculations and saved-fit checks do not enter the prediction. The QP uses \(v=\sqrt N x\) and \(F=\sqrt N Z/N\) with \(v+ND^TF=\sqrt N u\) and \(TNa_-Dv\le F\le TNa_+Dv\). These are the feasible polytope constraints. Positive scaling of the Euclidean objective preserves its minimizer.

The [raw records](path_bench/raw) contain six passes at each of 12 field/mesh cases with three noise modes. First pass and five repetitions are timed. Totals below cover those 864 predictions.

| Method | Reads | Returned numbers | Real instrument solves | Real fitted solves for output | Complex fitted solves for output | Real validation solves |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 4,752 | 4,752 | 4,860 | 0 | 0 | 0 |
| One clipped | 216 | 146,880 | 216 | 216 | 16,848 | 216 |
| Two clipped | 432 | 293,760 | 432 | 216 | 16,848 | 216 |
| Projection | 216 | 146,880 | 216 | 216 | 16,848 | 216 |

The scalar arm incurred two extra solves on the smallest shift at every finest-grid run. All 54 such readings exhausted the two corrections with diagnostics above the internal trigger \(0.04\delta\) and within the external budget. Projection performed 2,700 optimizer iterations over 216 solves, all reporting Solved. The sparse KKT work is timed but its individual factorizations are unreported. Validation is separately timed at 0.1330 wall and 0.1319 CPU seconds in total. The additional memory profiling pass reruns all twelve combinations at \(N=2048\) on the layered case, adding 78 reads, 84 instrument solves, 9 local real and 702 local complex solves plus 3 QPs. Those runs are outside timing and have no separate validation. The recorded 73.92 MiB RSS high water is cumulative across methods. Python peaks omit untracked native memory.

The [run script](path_bench/run_saved_seed.py) measures prediction starting at the first read. The [setup file](path_bench/raw/setup.json) records imports at 1.069 wall seconds, rule retrieval at 0.00162 and fresh certification at 0.1060. Earlier scalar design and check were 4.149 and 0.1846 wall seconds, charged separately. Field construction across sizes cost 0.00713 wall and 0.00599 CPU seconds. True-matrix setup cost 0.00182 wall and 0.00181 CPU seconds. The twelve [reference evaluations](path_reference/proof.md) used 12 real and 336 complex shifts, all in Acb arithmetic, with 348 residual checks and no retries. They took 2.701 wall and 1.974 CPU seconds, including 0.720 wall and 0.702 CPU seconds of certification. The maximum reference width is \(2.23\cdot10^{-16}\) or less. Input conversion, source and perturbation preparation, file handling, startup failures and memory runs lack complete separate timings. Prediction timings alone are unsuitable as total experiment time. No thread-count record accompanies the raw seed.

The finest-grid [summary](path_bench/summary.csv) has repeated median prediction wall times in the shared state mode of 6.53 ms for scalar, 13.02 ms for one clipped, 12.58 ms for two clipped and 86.54 ms for projection. Maximum absolute errors there are respectively \(7.41\cdot10^{-5},3.31\cdot10^{-5},2.37\cdot10^{-5},8.60\cdot10^{-7}\). These compare the same output and a common input tolerance, with different attained output errors. They cannot establish a speedup at equal attained error. The scalar rule was optimized for unrestricted nonnegative spectra. The known mass 1/4 at zero contributes signed bias \((a+\sum w_j-1)/4\approx-5.42413\cdot10^{-5}\) before noise. The frozen test leaves it intact. This benchmark alone gives no optimal scalar cost on the path class.

## Precision audit

All three original hash manifests passed. The [repeatable check](path_cost_checks.py) and its [log](path_cost_checks.log) are separate from the frozen run. The check confirms identical bills and values across repetitions, then reproduces the first read at each distinct case, mode and shift. It matches all stored bills, every scalar prediction and every saved first fitted input. It computes 128-bit Arb flux residuals against the binary64 edges with exact \(T=2/25\) and normalized source. For a normalized resolvent, the state error is at most the norm of the residual divided by the shift. In state mode the check adds the measured perturbation norm to the clean bound. Scalar dot-product error is also enclosed. The maxima are below \(4.965\cdot10^{-7}\) clean, \(2.452\cdot10^{-6}\) RHS and \(2.897\cdot10^{-6}\) state, within \(3\cdot10^{-6}\). State-mode reported residuals themselves reach \(7.53\cdot10^4\). The replayed scalar evaluation differs from exact dyadic evaluation by less than \(2.372\cdot10^{-15}\). Add this rounding allowance when using the rule certificate.

For each saved fitted field, a separate check bounds the exact fitted-state displacement by adding an Arb flux residual to the observed displacement. The projection fits all lie within \(9.693\cdot10^{-7}\) of the reported vector. This verifies proximity without requiring exact optimizer convergence. The audit consumed 882 real instrument solves and 108 fit solves, plus four rational solves for the determinant bracket, in 11.313 wall and 4.981 CPU seconds. These checks are additional work outside the original measurement.

At the finest mesh the smallest scalar shift is about \(7.71\cdot10^{-5}\). Comparison with constant paths puts the 2-norm condition number between \(5.22\cdot10^9\) and \(5.23\cdot10^{10}\). The observed budget does not guarantee binary64 residuals remain adequate on finer meshes. The local heat solver and the independently written reference both use parabolic quadrature. The latter uses different nodes, certified analytic bounds and verified linear-system residuals. Applying its analytic argument to the local formula with offset 1, step 1/12, 78 positive nodes and line shifts 3/4 and −4 gives a discretization plus truncation bound below \(6.0\cdot10^{-20}\) in exact arithmetic. The frozen local complex solves lack a separate floating-point error certificate. Comparison against the true reference interval certifies the observed final errors, without decomposing those errors into inverse and arithmetic contributions.
