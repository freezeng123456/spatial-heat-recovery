# Reusing one right-hand-side perturbation changes scalar heat prediction

For the [fixed physical interval](../../outputs/Renewal/fixed-path.md), suppose every scalar observation has the form
\[
 Y(s)=u^\top s(sI+A)^{-1}(u+r)+e(s),\qquad
 \|r\|_2\le\delta\le1,\quad |e(s)|\le\epsilon .
\]
One unknown vector r is shared across all shifts for each input field. The desired output is still \(P=u^\top e^{-TA}u\). The shared part models the deliberate residual perturbation in the [blind cost comparison](../../outputs/Renewal/path-results.md). Any remaining solve and readout errors require their own bound \(\epsilon\).

**Claim.** For \(n\ge4\) equally spaced shifts on \([\rho/T,2\rho/T]\), \(1\le\rho\le n\), the midpoint of the feasible range of P has worst absolute error at most
\[
 \delta+(C/n)^n+\epsilon(Cn/\rho)^n,                                  \tag{1}
\]
with \(C\) depending only on T and the fixed conductivity bounds. In particular \(\rho=n\) and \(n=(1+o(1))L/\log L\), \(L=\log(1/\delta)\), suffice for \(O(\delta)\) error when the shared model holds exactly or \(\log(1/\epsilon)\ge L+C_1 L/\log L\) for sufficiently large fixed \(C_1\). This is strictly below the [fixed-record lower count](path_shift_random.md) with shift-dependent bounded residuals, even when those residuals [preserve the total mass](path_random_audit.md#extension-to-residuals-preserving-total-mass). Both statements permit records fixed before any algorithm seed. The decisive restriction here is sharing the same vector across shifts.

Equation (1) bounds information in exact arithmetic. It does not bound the cost of computing the feasible midpoint or certify that a floating-point solve reaches the required secondary tolerance. The indicated n is sufficient. Its optimality is open in this argument.

## Proof of the upper bound

For a candidate field let \(\theta_j=T\lambda_j(A)\), including \(\theta_0=0\). For \(j\ge1\), comparison with the constant field gives \(\theta_j\ge4Ta_-j^2\) by the Neumann cosine eigenvalues. Write
\[
 B(z)=\sum_{j=0}^{N-1} b_j\,\frac{z}{z+\theta_j},
 \quad b_j=(u^\top q_j)(q_j^\top(u+r)),\qquad
 J(z)=\prod_{j=1}^{N-1}(1+z/\theta_j),
\]
where \(q_j\) are orthonormal eigenvectors and the zero-mode fraction is one. Then \(\sum |b_j|\le2\), \(B(sT)=Y(s)-e(s)\), and \(\sum b_j e^{-\theta_j}\) differs from P by at most \(\delta\) by contraction.

The product \(BJ\) is polynomial. Each canceled summand is bounded by \(|b_j|J(|z|)\), and \(J(|z|)\le e^{C\sqrt{|z|}}\) by bounding the sum of \(\log(1+|z|/(4Ta_-j^2))\) by its integral from zero. For any two feasible candidates,
\[
 F(z)=(B_1(z)-B_2(z))J_1(z)J_2(z)
\]
is therefore polynomial with \(|F(z)|\le C e^{C\sqrt{|z|}}\) and \(|F(z_i)|\le C\epsilon e^{C\sqrt{\rho}}\) at \(z_i=\rho(1+i/(n-1))\), \(0\le i<n\).

Let p interpolate F on those nodes. The sum of reciprocal Lagrange denominators in absolute value is \((n-1)^{n-1}(2/\rho)^{n-1}/(n-1)!\). For \(|z|\le n^2/2\) this and the interpolation remainder on \(|\zeta|=n^2\) give
\[
 |p(z)|\le C\epsilon e^{C\sqrt{\rho}}[C(2+|z|/\rho)]^{n-1},\qquad
 |F(z)-p(z)|\le C e^{Cn}\left(\frac{2\rho+|z|}{n^2-2\rho}\right)^n .
\]

On \(w=1+iy\), \(R=|w|\), each \(|1+w^2/\theta|\ge R\Re(1/w+w/\theta)\ge1/R\). For \(j>C_0 R\) with \(C_0\) sufficiently large, \(R^2/\theta_j\le1/2\), so those inverse factors have log at most \(2R^2/\theta_j\). Summing both ranges gives
\[
 |J(w^2)^{-1}|\le e^{C R\log(2R)}\le C' e^{y^2/4}.
\]
For either candidate the exact inversion is
\[
 \sum_j b_j e^{-\theta_j}
 =\frac{1}{\pi i}\int_{1-i\infty}^{1+i\infty} e^{w^2}B(w^2)\frac{dw}{w}.
\]
Indeed \(w/(w^2+\theta)\) is the average of \(1/(w\pm i\sqrt\theta)\). Laplace expansion followed by the Gaussian integral gives \(\pi^{-1/2}\int_0^\infty e^{-t^2/4}\cos(t\sqrt\theta)\,dt=e^{-\theta}\). The same fractions give \(|B(w^2)/w|\le2\).

For the difference, the part \(|y|>n/2\) costs \(O(e^{-n^2/4})\). On the remaining interval \(|w^2|\le n^2/2\). Divide the interpolation bounds by the determinants and integrate, using
\(\int_{\mathbb R}e^{-y^2/2}(2n+1+y^2)^n\,dy\le(Cn)^n\).
The resulting bound on the pair's perturbed heat gap is \((C/n)^n+\epsilon(Cn/\rho)^n\) after enlarging C. Add \(2\delta\) for the two true heat values and halve the diameter. The finite mesh parameter sets are compact, so the range endpoints exist. This proves (1).

For example take the smallest sufficiently large integer n with \(n\log(n/C)\ge L\). Then \(n\sim L/\log L\), and \(\epsilon\le\delta(Cn/\rho)^{-n}\) suffices. The log precision required by this bound is \(2L+O(n)\) for \(\rho=1\) and \(L+O(n)\) for \(\rho=n\).

The upper bound also covers the deliberate shared **state** perturbation in the same comparison. A common vector added to every returned state adds one scalar offset \(\beta\) to every reading, \(|\beta|\le\delta\). Add this offset to \(b_0\) in the proof. The signed measure still has variation at most two and the perturbed heat differs from P by \(\beta\).

## A matching error floor with exact readout

For \(a_-<a_+\), the worst error over meshes is at least \(c_T\delta\) even with the complete record and zero-mean shared residual. Take \(N=4\), so \(u=e_1\). Around an interior homogeneous conductivity a, increase the first face by t in one field and the last face by t in its reflection. The two matrices have identical spectra. At the homogeneous field, all projections of \(e_1\) on unit cosine eigenvectors are nonzero. The eigenvalues are simple. For small t choose smooth normalized eigenvectors \(q_j\) of the first field and their reflections \(\tilde q_j\) of the second. Set \(\alpha_j=e_1^\top q_j\), \(\beta_j=e_1^\top\tilde q_j\).

Use zero residual for the first field. In the second take the single vector
\[
 r=\sum_j\frac{\alpha_j^2-\beta_j^2}{\beta_j}\,\tilde q_j .
\]
Its constant component vanishes and \(\|r\|_2=O(t)\), since the squared projections agree at \(t=0\). This makes every reading identical, by equality of the signed spectral weights.

The true heat gap has nonzero derivative at zero. For the homogeneous field write \(g(\tau)=D e^{-\tau A}e_1=e^{-16a DD^\top\tau}e_1\) in face coordinates. Its entries are nonnegative, and \(g_1(\tau)-g_3(\tau)=e^{-32a\tau}\) since the face vector \(e_1-e_3\) has eigenvalue two for \(DD^\top\). The two directional heat derivatives are \(-16\int_0^T g_i(v)g_i(T-v)\,dv\) for \(i=1,3\), which differ strictly. Taking t a sufficiently small fixed multiple of \(\delta\) gives two admissible fields separated in heat by at least \(c\delta\). Their fixed common record also gives the lower bound for randomized expected absolute error. This example establishes the error floor over meshes, without asserting a count lower bound on a four-cell mesh.
