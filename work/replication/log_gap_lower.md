# Quantitative cost of losing the spatial readout

Take the [fixed-interval experiment](../../outputs/Renewal/fixed-path.md) with \(r=1/4\). Write \(L=\log(1/\delta)\) and let \(E_\delta\) be the supremum over meshes of the optimal worst absolute error, when the entire normalized scalar record is available with absolute error at most \(\delta\). The mesh is known. Then
\[
 \liminf_{\delta\downarrow0}
 \frac{\log(E_\delta/\delta)}{(\log L)^2}
 \ \ge\ \frac{4(1-r)^2}{\pi^2 a_- T}.                      \tag{1}
\]
The same lower bound holds for randomized algorithms under worst expected error. The hard fields differ from an interior constant by \(O(\sqrt\delta)\) in sup norm. The proof quantifies the [failure of a scalar Lipschitz bound](../../outputs/Renewal/path-scalar-gap.md). The farther side of the physical source supplies the larger strip for this argument.

## 1. Quantitative linearization

Fix \(a\in(a_-,a_+)\). At the homogeneous field denote derivatives with respect to face conductivities by \(P'b\) and \(H'b\) for the heat and the entire record. Take real b supported on the right of the source boundary. Uniformly for \(\|b\|_\infty\le1\) the errors of the linear expansions at step \(\epsilon\) are at most \(C\epsilon^2\), independent of N and s. For a direct proof write \(A=A(a)\), \(A'=A'(b)\); on the complement of constants
\[
 A'=A^{1/2}M A^{1/2},\qquad \|M\|\le 1/a .
\]
There is no action on the kernel. On \(|\arg s|\le2\pi/3\), \(\|A^{1/2}(s+A)^{-1}A^{1/2}\|\le2\) and \(\sqrt{|s|}\|A^{1/2}(s+A)^{-1}\|\le1\), by \(|s+\lambda|\ge(|s|+\lambda)/2\). Thus the resolvent series for \(s(s+A+\epsilon A')^{-1}\) has a uniformly bounded quadratic remainder after factoring the two outer half-powers. For heat, invert on the radius-one arc and rays at angles \(\pm2\pi/3\). The integral of \(|e^{sT}ds/s|\) is finite there. This proves the second estimate.

Take \(\epsilon=c\sqrt\delta\) with c sufficiently small. If \(\|b\|_\infty\le1\) and \(\|H'b\|_\infty\le\sqrt\delta\), then the two fields a and \(a+\epsilon b\) fit a common midpoint record, so \(\epsilon|P'b|\le2E_\delta+C\epsilon^2\). Put \(M_\delta=1+E_\delta/\delta\). Homogeneity gives for every b
\[
 |P'b|\le C M_\delta\left(\sqrt\delta\|b\|_\infty+\|H'b\|_\infty\right).
\]
Apply Hahn–Banach on the graph of \(b\mapsto H'b\) with the indicated sum norm. There is a signed measure \(\nu_N\) on the compactified shift axis of total variation at most \(C M_\delta\) such that
\[
 \sum_{i>rN}^{N-1}\left|\partial_{a_i}P-
           \int\partial_{a_i}H(s)\,d\nu_N(s)\right|
 \le C M_\delta\sqrt\delta .                                  \tag{2}
\]
The sum notation here ranges from \(i=rN+1\) to \(N-1\).

## 2. A bounded analytic approximation on a strip

Use \(y=1-i/N,\ d=1-r\). Reversing the [sensitivity calculation](../../outputs/Renewal/path-scalar-gap.md) exchanges r and \(1-r\) in the hyperbolic numerator, since the unit jump in \(Du\) has the same magnitude when reflected. With \(k=\sqrt{s/a}\), the right-face sensitivities multiplied by N converge to
\[
 G_s(y)=-\frac4a\,\sinh^2(ky)\frac{\sinh^2(rk)}{\sinh^2 k},
 \qquad G(y)=\mathcal L^{-1}[G_s(y)/s](T).
\]
Convergence of the record derivative is uniform over \(s\ge0\) and on compact subintervals of \(0\le y<d\), including zero. Heat convergence follows by the same sector domination. Fix \(\delta\) and take a weak-* subsequence in (2). Uniform continuity of the kernel on compact subintervals times the compactified axis gives uniform convergence of the integrated terms there. The Riemann sums and even symmetry yield, for every \(d'<d\),
\[
 J(y)=\int G_s(y)\,d\nu(s),\qquad
 \int_{-d'}^{d'}|G(y)-J(y)|\,dy\le C M_\delta\sqrt\delta,
 \qquad \|\nu\|_{\rm TV}\le C M_\delta .                        \tag{3}
\]
The signed measure may depend on \(\delta\). On any strictly smaller vertical strip \(|\Re z|\le d'<d\), both J and its derivative have sup norm at most \(C_{d'} M_\delta\), using exponential decay in k.

Expanding the hyperbolic ratio as in the sensitivity proof gives
\[
 G'(iv)=C_a i\, e^{v^2/(aT)}\,S(v),\qquad
 S(v)=\sum_b c_b e^{-b^2/(aT)}\sin(2bv/(aT)),
\]
with \(C_a\ne0\), \(b=j+d,j+1,j+2-d\) and coefficients \((j+1)(1,-2,1)\) for nonnegative integers j. The function S is periodic and not identically zero. The same expansion on any fixed vertical strip gives \(|G'(x+iv)|\le C e^{v^2/(aT)}\) by Gaussian summability. Integration up a vertical line then gives \(|G(x+iv)|\le C e^{v^2/(aT)}\), since the integral of \(e^{w^2/(aT)}\) from zero to v is \(O(e^{v^2/(aT)})\) in modulus.

Define \(F(z)=e^{z^2/(aT)}(G(z)-J(z))\). For \(0<b_0<d'<d\), this is analytic and bounded by \(C M_\delta\) on the closed strip \(|\Re z|\le d'\). Its derivative on \([-b_0,b_0]\) is bounded by \(C M_\delta\). From (3) and the derivative bound on an intermediate interval,
\[
 \sup_{[-b_0,b_0]}|F|\le C M_\delta\delta^{1/4}.
\]
For example average over a real interval of radius \(\delta^{1/4}\) about each point and bound the displacement by the derivative.

## 3. Propagation to an imaginary spatial coordinate

Set \(\beta=\pi/(2b_0)\). By the maximum principle in \(|x|\le b_0,\ v\ge0\),
\[
 |F(x+iv)|\le C M_\delta
     \exp[-(L/4)e^{-\beta v}\cos(\beta x)] .                  \tag{4}
\]
Indeed the exponent is harmonic and zero on the sides, with bottom values at least \(-L/4\). Apply the bound in finite rectangles and then send the upper height to infinity; its boundary discrepancy is at most \(L e^{-\beta H}/4\).

Choose \(v=\beta^{-1}(\log L-3\log\log L)+O(1)\) where \(|S(v)|\ge c_0>0\). Periodicity permits a bounded displacement. On a disk of fixed sufficiently small radius around \(iv\), (4) gives \(C M_\delta e^{-c(\log L)^3}\). The same bound up to a fixed factor holds for \(F'(iv)\). If \(M_\delta\ge\exp(2v^2/(aT))\), the desired bound is immediate. Otherwise
\[
 e^{-v^2/(aT)}|G'(iv)-J'(iv)|
 \le |F'(iv)|+2v|F(iv)|/(aT)=o(1).
\]
Since \(|J'(iv)|\le C M_\delta\), it follows that \(M_\delta\ge c e^{v^2/(aT)}\). Divide its logarithm by \((\log L)^2\), let \(b_0\uparrow d\) and finally \(a\downarrow a_-\). This proves (1). All limits in the proof take the mesh supremum before the small-noise limit.

The scalar discrepancy mechanism also works with a certified normalized right-hand-side residual, by adding the constant-mode displacement described in the sensitivity proof and rescaling \(\delta\) by a fixed factor.
