# No mesh-uniform linear scalar error even for a constant source

Fix \(T>0\), Dirichlet endpoints on \([0,1]\), mesh \(h=1/(n+1)\), interior source \(u_j=1/\sqrt n\), and edge conductivities in \([1/2,3/2]\). Write \(A=\nabla_h^*a\nabla_h\), \(H(s)=u^Ts(s+A)^{-1}u\), \(f=u^Te^{-TA}u\). For scalar records with pointwise absolute error \(\delta\), the minimax error with the whole positive axis satisfies
\[
 \lim_{\delta\downarrow0}\frac{\sup_n E_n(\delta)}{\delta}=\infty.
\]
Together with [the spectral counting upper bound](path_scalar_count.md) this locates the exponent and rules out a bounded prefactor. It does not give a divergence rate.

Perturb the constant field by \(\epsilon b(y)\) at edge midpoints \(y=x-1/2\), for smooth real \(b\) compactly supported inside \((-1/2,1/2)\). Denote derivatives at zero by dots. Put \(k=h^{-1}\operatorname{arcosh}(1+sh^2/2)\). Solving the constant-field difference equation gives
\[
 ((s+A)^{-1}u)_j=\frac{1-\cosh(k(jh-1/2))/\cosh(k/2)}{s\sqrt n}.
\]
Since \(2\sinh(kh/2)=h\sqrt s\), differentiation gives exactly
\[
 \dot H_n(s)=\frac1n\sum_e b(y_e)D_k(y_e),\qquad
 D_k(y)=-\frac{\sinh^2(ky)}{\cosh^2(k/2)} .
\]
The map \(s\mapsto k\) covers the positive axis. Thus \(\sup_s|\dot H_n(s)|\to\sup_k|\int bD_k|\) by uniform Riemann convergence. On the support of \(b\), the kernels and their first spatial derivatives are uniformly bounded by the positive distance to the edges.

Also \(\dot f_n\to\int b D_T^{\rm heat}\), the continuum Dirichlet heat sensitivity for source 1. To see this, differentiate the exponential by integrating the two heat factors at times \(t,T-t\) with the perturbation between them. Expand each in normalized discrete sines \(\phi_j\). The source coefficients satisfy \(|u^T\phi_j|\le C/j\) by summing the sine progression, the eigenvalues satisfy \(4j^2\le\lambda_j\le\pi^2 j^2\), and the perturbation entry is bounded by \(\|b\|_\infty\sqrt{\lambda_i\lambda_j}\) by the gradient form. Thus the absolute double sum is dominated by
\[
 C\|b\|_\infty\sum_{i,j\ge1} e^{-4i^2t-4j^2(T-t)}
 \le C'\|b\|_\infty/\sqrt{t(T-t)}.
\]
Fixed modes converge by Riemann sums to the corresponding continuum gradient forms and source coefficients. This proves the limit.

The continuum resolvent has the same formula with \(k=\sqrt s\). By the heat semigroup Laplace identity, the time transform of the heat sensitivity is \(D_{\sqrt s}(y)/s\), understood against compactly supported \(b\). Expanding \(1/(1+e^{-k})^2\) and using \(\mathcal L^{-1}[e^{-a\sqrt s}/s]=\operatorname{erfc}(a/(2\sqrt T))\) gives
\[
 D_T^{\rm heat}(y)=-\sum_{j\ge1}(-1)^{j-1}j
 \left[
 \operatorname{erfc}\frac{j-2y}{2\sqrt T}+
 \operatorname{erfc}\frac{j+2y}{2\sqrt T}-
 2\operatorname{erfc}\frac{j}{2\sqrt T}\right].
\]
Termwise Laplace transformation is absolutely summable for positive \(s\) on each compact interior interval, by the geometric decay of the transforms of the positive erfc terms. The series is entire in \(y\) by local uniform Gaussian tail bounds, also seen by differentiating and using its value zero at \(y=0\). In particular
\[
 (D_T^{\rm heat})'(iv)=
 -\frac{4i e^{v^2/T}}{\sqrt{\pi T}}
 \sum_{j\ge1}(-1)^{j-1}j e^{-j^2/(4T)}\sin(jv/T).
\]
It is unbounded because the periodic factor has nonzero first Fourier coefficient.

Suppose \(|\dot f_n|\le C\sup_s|\dot H_n(s)|\) uniformly in \(n,b\). Passing to the limit yields a bounded linear functional \(\int b D_T^{\rm heat}\) on the subspace of \(C_0((0,\infty))\) formed by \(k\mapsto\int bD_k\). Vanishing at both ends follows from interior support. Hahn–Banach and the representation of bounded linear functionals on \(C_0\) give a finite real signed measure \(\nu\) such that
\[
 D_T^{\rm heat}(y)=\int D_k(y)\,d\nu(k).
\]
Equality holds on the open real interval by testing against all \(b\). It extends to \(|\Re y|<1/2\) by analyticity and the uniform bound \(|D_k(y)|\le1\) there. The derivative of the right side on \(i\mathbb R\) is bounded by \(\|\nu\|_{\rm TV}\sup_{k>0} k/\cosh^2(k/2)\), a contradiction.

For arbitrary \(M\) choose a fixed mesh and perturbation with \(|\dot f_n|>4M d\), \(d=\sup_s|\dot H_n(s)|>0\). A zero scalar derivative at every shift would also give zero heat derivative by Laplace uniqueness. Compare the constant field to the field perturbed by \(\epsilon=\delta/d\). For all sufficiently small \(\delta\) the coefficients remain admissible and the scalar gap is at most \(2\delta\) uniformly in \(s\). The Taylor remainder is uniform because the finite positive definite matrix family has a common positive minimum eigenvalue near zero perturbation and the second resolvent derivative is bounded by \(2s\|\dot A\|^2/(s+\lambda_{\min})^3\). Their common midpoint record forces error at least half the target gap, exceeding \(M\delta\). This also covers randomized expected absolute loss under a fixed record. Since \(M\) was arbitrary, the asserted divergence follows.
