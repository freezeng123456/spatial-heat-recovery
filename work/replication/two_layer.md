# Sharp scalar obstruction from two layers of a fixed interval

Consider the fixed left-quarter experiment in [fixed-path.md](../../outputs/Renewal/fixed-path.md). Let \(E_\delta\) denote the supremum over all meshes of the optimal worst absolute error for recovering the same scalar heat return from the whole positive scalar record with additive error at most \(\delta\). Assume \(0<a_-<a_+\), \(L=\log(1/\delta)\), and fixed \(T>0\). Then
\[
 \liminf_{\delta\downarrow0}
 \frac{\log(E_\delta/\delta)}{(\log L)^2}
 \ \ge\ \frac4{\pi^2 a_- T}.                                  \tag{1}
\]
The [matching upper estimate](log_gap_upper.md) uses growth of the two characteristic determinants. This note strengthens the [single-layer argument](log_gap_lower.md). The two-layer device matters even though both background conductivities may be chosen arbitrarily close to the same constant. The hard perturbations about each background are arbitrary small changes of the conductivities within those layers. Restricting the unknowns to just two numbers would be a different problem.

## 1. Work on the continuum before taking a derivative

On the unit interval let the positive Neumann operator have quadratic form \(\int_0^1 a(x)|v'(x)|^2dx\) on \(H^1\); write \(u=2\mathbf1_{[0,r]}\), \(r=1/4\). Any two bounded elliptic, piecewise continuous fields with finitely many pieces and with scalar record discrepancy strictly below \(2\delta\) give a lower bound on \(E_\delta\) equal to half their heat gap.

Here is a justification of the discretization step. Sample a field on the interior faces of the equal-cell meshes. At fixed positive s the normalized resolvent vector, in physical coordinates, minimizes
\[
 N\sum_i a(i/N)|v_{i+1}-v_i|^2+\frac{s}{N}\sum_i|v_i-u_i^{\rm phys}|^2 .
\]
Piecewise linear interpolation between cell centers and constant extension to the ends gives an \(H^1\) bound and compactness in \(L^2\). On the strips joining centers the sampled conductivities converge almost everywhere to a and are uniformly bounded. The products of their square roots with the interpolated derivatives converge weakly along each convergent subsequence, by testing against fixed \(L^2\) functions. This gives the energy lower limit. Cellwise constant and linear interpolants differ by \(O(N^{-1})\) in \(L^2\) for bounded energy, so the mass term has the claimed limit. Sampling smooth comparison functions gives the opposite inequality via density. Strict convexity identifies the limit. The scalar records converge pointwise, and uniformly on \([0,\infty]\) by monotonicity in s and continuity of the limiting record, with identical endpoint values \(r,1\). Heat convergence follows since the constants and resolvents span a uniformly dense subspace on the compactified spectral interval. Products with distinct poles reduce by partial fractions, powers follow by uniform limits of divided differences, and the resulting algebra separates points. Thus sufficiently fine common meshes reproduce the records with the required slack and preserve the target gap in the limit.

## 2. A simultaneous analytic approximation in the two layers

Choose fixed interior conductivities \(a_1,a_2\) on the left and right, and optical lengths
\[
 d_1=r/\sqrt{a_1}=ph,\qquad d_2=(1-r)/\sqrt{a_2}=qh ,
\]
where p and q are relatively prime integers at least two and \(h>0\). Write \(M=p+q\). The position in each layer is measured from the outside end in units of the local square root of conductivity. Set \(k=\sqrt s\) and
\[
 D(k)=\sqrt{a_1}\sinh(d_1k)\cosh(d_2k)+\sqrt{a_2}\sinh(d_2k)\cosh(d_1k),
 \qquad
 F_j(x;s)=\frac{\sinh^2(kx)\sinh^2(jhk)}{D(k)^2}.
\]
The two derivative kernels in these coordinates are nonzero constant multiples of \(F_q(x;s)\), \(0<x<ph\), and \(F_p(x;s)\), \(0<x<qh\). Indeed the normalized resolvent solves the scalar ODE with expressions \(2+B\cosh(kx)\) and \(C\cosh(kx)\). Continuity of value and flux gives \(B=-2\sqrt{a_2}\sinh(d_2k)/D(k)\), \(C=2\sqrt{a_1}\sinh(d_1k)/D(k)\). A conductivity perturbation b in physical coordinates has record derivative \(-s^{-1}\int b\,(\partial_{\rm phys}v_s)^2\). The coordinate Jacobians and the constants independent of frequency can be divided out. The squares here are analytic squares, with no complex conjugation on continuation.

Let \(F_j^T(x)\) denote the inverse Laplace transform in s of \(F_j(x;s)/s\) at T. As in [the uniform form estimate](log_gap_lower.md#1-quantitative-linearization), the heat derivative kernels are the same constants times \(F_q^T,F_p^T\). The form factorization uses the bounded map \(v\mapsto\sqrt a\,\partial_{\rm phys} A^{-1/2}v\) on the complement of constants, an isometry there. Inversion and differentiation interchange by the uniform sector bound, which applies also to bounded form perturbations of the continuum operator.

Put \(K_\delta=1+E_\delta/\delta\). On real perturbations continuous separately on the two closed layers use the sum norm \(\sqrt\delta\|b\|_\infty+\|H'b\|_\infty\) as in the one-layer proof. For each nonzero direction b set \(R=\max(\|b\|_\infty,\delta^{-1/2}\|H'b\|_\infty)\). Perturb by \(c\sqrt{\delta}\,b/R\). Its linear record change is at most \(c\delta\) and the remainder is at most \(C c^2\delta\). Choosing c small leaves strict record slack. By Section 1, the heat change is at most \(2E_\delta\), so \(|P'b|\le C K_\delta\sqrt\delta R\), bounded by \(C K_\delta\) times the sum norm. This uses the [reviewed normalization](second_order_audit.md). Extending the functional from the graph yields **one common** signed measure \(\nu\) with total variation at most \(C K_\delta\). With
\[
 E_j(x)=F_j^T(x)-\int F_j(x;s)d\nu(s)
\]
one has
\[
 \int_{-ph}^{ph}|E_q(x)|\,dx+\int_{-qh}^{qh}|E_p(x)|\,dx
       \le C K_\delta\sqrt\delta.                            \tag{2}
\]
The factor two is from even symmetry. The record derivative at the two endpoint shifts is zero, interpreted in the integrated sense at the interface. This follows also by the bounded form estimate and spectral dominated convergence. For positive real s the kernels stay bounded on their physical intervals, so the interchange in the measure pairing is valid. No regularity of \(\nu\) is needed.

On any compact subset of \(|\Re x|<(M-j)h\), including a fixed margin from both ends, the integral term and its derivatives are bounded by \(C K_\delta\), uniformly even as \(|\Im x|\to\infty\). In fact the real k decay is exponential with margin, and at zero the hyperbolic numerator removes the denominator zero. The heat term is entire as shown below. On the real intervals with any fixed interior margin this and (2) imply
\[
 |E_q'(x)|\le C K_\delta\delta^{1/8},\qquad
 |E_p'(y)|\le C K_\delta\delta^{1/8}.                         \tag{3}
\]
First average over intervals of radius \(\delta^{1/4}\) using the first derivative bound, then use a difference quotient of step \(\delta^{1/8}\) with the second derivative bound. Constants throughout can depend on the fixed background and margin.

## 3. Extend the available width by coprime translations

We claim that
\[
 |E_1'(x)|\le C K_\delta\delta^{1/8}
 \quad (|x|\le (M-3)h).                                     \tag{4}
\]
This step is algebraic and does not analytically continue either of the two errors across the ends of its own interval.

Let \(n=2M-2\). In the space of real polynomials of degree at most \(n-1\) divisible by \((X-1)^2\), a basis consists of
\[
 X^j(X^p-1)^2,\quad 0\le j<n-2p,\qquad
 X^j(X^q-1)^2,\quad 0\le j<n-2q .
\]
The dimension and the number of polynomials are both \(n-2\). After division by \((X-1)^2\) the two generators are coprime. In any relation the first multiplier must contain the second divided generator, whose degree \(2q-2\) is greater than its allowable degree \(n-2p-1\), proving independence.

Write any x in (4) as \(x=z_i\), where
\[
 z_j=\xi+(j-(n-1)/2)h,\quad 0\le j<n,\quad |\xi|\le h/2,
 \qquad 1\le i\le n-2 .
\]
These windows cover the interval. All \(z_j\) have modulus at most \((M-1)h\). Expand \(X^{i-1}(X-1)^2\) in the displayed basis and let the polynomial coefficients act on the list \(\sinh(2kz_j)\). A centered second difference of span \(ph\) is \(4\sinh^2(kph)\sinh(2kz_{j+p})\), and likewise for q and 1. Multiplying by \(k/(4D(k)^2)\) expresses \(F_1'(x;s)\) as a fixed linear combination of \(F_p'(z_{j+p};s)\) and \(F_q'(z_{j+q};s)\). These arguments have modulus at most \((q-1)h\) and \((p-1)h\), respectively. Thus the required margin in (3) is at least h. Only finitely many coefficient lists occur. This identity holds for positive real s, hence also for the heat inversions by uniqueness or analytic continuation. Subtract the same signed measure integral throughout. This proves (4).

## 4. Vertical growth fixes the constant

The following calculation works for \(j=1,p,q\). With \(X=e^{-2hk}\), \(\rho=(\sqrt{a_1}-\sqrt{a_2})/(\sqrt{a_1}+\sqrt{a_2})\),
\[
 \frac{\sinh^2(jhk)}{D(k)^2}
 =\frac{4}{(\sqrt{a_1}+\sqrt{a_2})^2}
 \frac{X^{M-j}(1-X^j)^2}{[1-X^M+\rho(X^q-X^p)]^2}
 =\sum_{\ell\ge M-j} c_\ell e^{-2\ell hk}.
\]
The first coefficient is nonzero, and the coefficients grow at most exponentially. On an inversion contour of sufficiently large radius and rays of angles \(\pm2\pi/3\) the series converges absolutely and the derivative inversions for real \(|x|<(M-j)h\) interchange with it. Inverting \(k\sinh(2kx)e^{-2\ell hk}/s\) gives
\[
 (F_j^T)'(x)=\frac{1}{2\sqrt{\pi T}}\sum_{\ell\ge M-j}c_\ell
 \left(e^{-(\ell h-x)^2/T}-e^{-(\ell h+x)^2/T}\right).
\]
These series converge locally uniformly on the complex plane. The corresponding primitive vanishes at zero. On vertical strips of bounded real width the derivative grows at most as \(C e^{(\Im x)^2/T}\). At \(x=iv\), \(e^{-v^2/T}(F_1^T)'(iv)\) is a nontrivial periodic sine sum with a fixed nonzero first coefficient.

Let \(b=(M-3)h\). The function \(e^{z^2/T}E_1'(z)\) is bounded by \(C K_\delta\) on \(|\Re z|\le b\). On the real base it is at most \(C K_\delta\delta^{1/8}\) by (4). Harmonic comparison in the upper half-strip gives at \(z=iv\)
\[
 |e^{-v^2/T}E_1'(iv)|\le C K_\delta
 \exp\!\left[-(L/8)\exp\{-\pi v/(2b)\}\right].
\]
Use the harmonic function \(e^{-\pi\Im z/(2b)}\cos(\pi\Re z/(2b))\) as in the [one-layer proof](log_gap_lower.md). Choose \(v=(2b/\pi)(\log L-3\log\log L)+O(1)\) at a point where the normalized sine sum is bounded away from zero. If \(K_\delta\ge e^{2v^2/T}\) there is nothing further to prove. Otherwise the right side tends to zero. The derivative of the measure integral is bounded by \(C K_\delta\) at this point. Hence \(K_\delta\ge c e^{v^2/T}\) and the limiting lower coefficient is at least \(4b^2/(\pi^2 T)\).

Finally choose \(q=3p+1\) and \(a_1=a_2(q/(3p))^2\), with \(a_2\downarrow a_-\) strictly inside the allowed bounds as \(p\to\infty\). The ratio of optical lengths is exactly \(p/q\). The width \(b=d_1+d_2-3h\) tends to \(1/\sqrt{a_-}\). Every small-noise limit was taken at a fixed pair of layer values before changing the background. This proves (1).
