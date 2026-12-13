# Independent check of the two hidden-interval examples

## Finding

I found no failure in the [bounded-potential construction](killing_path.md) or its [heat certificate](killing_path.py). The quantifiers matter. With a common potential chosen separately on each mesh, both vectors can coincide exactly. For the **single fixed continuum potential sampled on all meshes**, both exact discrete vectors distinguish the two conductivities for every sufficiently fine mesh. For each reading their Euclidean separation and the smallest attainable common relative residual are both of order \(h^2\). Thus the fixed-potential pair still defeats any mesh-uniform error bound tending to zero with the residual. The scalar heat gap stays above \(9\cdot10^{-6}\). These conclusions use only the two prescribed shifts and the stated source.

## Checks on the original argument

* With \(g_j=a_j(v_{j+1}-v_j)/h\), the diffusion term at cell \(j\) is \((g_{j-1}-g_j)/h\). The sign of the forcing in \(g_j-g_{j-1}=h((q_j+s)v_j-f_j)\) is negative. For a plateau through cell \(m+1\), all edges through \(m\) contribute zero. Returning to the normalized reading multiplies the raw solution by \(2s\sqrt h\).
* For the 12 cells the nine reductions eliminate all cells strictly right of 3. Cell 2 requires \(w/v=1-r/c\), hence \(p+Z(s)=r(2c+s)/(c-r)\). The stated secant and the two rational parameters give both identities. In the integer heat loop, after division by \(k!H^k\) the denominator is \(\sum_{j=0}^k32^j/j!\), the numerator is the same sum with each summand multiplied by \(3u^TP^ju\). The zero weights at the exterior edges remove the wrapped array accesses. Normalizing incurs at most the omitted Poisson probability since the observable is in \([0,1]\).
* In the continuum transfer the forcing decreases the terminal flux, so the required starting value is \(D_s/B_s\). The eigenfunction norm identity follows by adding the constant \(v^2-g^2/(aw)\) to \((vg)'/w\) and integrating. Interval division handles both signs of \(w\) by reducing to positive denominator and selecting each extreme according to the numerator sign. The series remainders enclose both signs of \(z\). The seven disjoint flux sign changes exhaust the spectrum below 240 because the eighth eigenvalue is at least \(49\pi^2/2\). No cancellation assumption enters the positive tail estimate. Re-running the integer tests reproduced the finite gap and the continuum gap enclosure in [the saved check](killing_path_check.txt).
* Mesh-dependent matching needs neither uniqueness of the potential root nor an estimate of its derivative. The fixed bracket has opposite signs at its endpoints. Uniform convergence preserves those signs eventually. Every convergent subsequence of parameters has a limiting root in that bracket, and the spectral test covers the whole bracket. This proof gives no practical first mesh size.

## Fixed coefficients and exact discrimination

Use \(p,r\) from any continuum root in the certified bracket. Fix one shift \(s\). Write \(b_N\) for the raw sequence propagated from \(v_1=1/(s+r), g_0=0\) with the original forcing. Do not enforce the right boundary yet. Both conductivities give the same sequence because the first \(m\) outgoing fluxes vanish. Let \(E_N\) denote its terminal flux. I obtain
\[
 E_N=h^2 e_s+O(h^4),\qquad -29<e_{25/2}<-28,\quad 100<e_{25}<101.
\]
In particular the required correction to the plateau does not vanish on sufficiently fine meshes.

Here is a derivation. On the right block, \(a=1/2\) throughout. Introduce a value at each face by going half a step from each center using the flux on that face. These values agree from both sides. The initial face value equals \(v_{m+1}\) since the flux is zero. On a cell with \(w=q+s\), subtract \(f/w\) from the face values during the transfer. The cell matrix is
\[
 \begin{pmatrix}
 1+h^2 w/(2a)&(h/a)(1+h^2 w/(4a))\\
 hw&1+h^2 w/(2a)
 \end{pmatrix}.
\]
The final half step only updates the value. Put \(k=\sqrt{w/a}\), \(k_h=2\operatorname{arsinh}(hk/2)/h\), \(\rho_h=\sqrt{aw}/\sqrt{1+h^2 k^2/4}\). For a whole layer of length \(L\), the matrix power has diagonal \(C_h=\cosh(Lk_h)\), upper entry \(J_h=\sinh(Lk_h)/\rho_h\), lower entry \(K_h=\rho_h\sinh(Lk_h)\), by hyperbolic addition. These are analytic in \(h^2\) near zero. At zero their derivatives with respect to \(h^2\) are
\[
 \dot C=-k^2 LK/(24a),\qquad
 \dot J=k^2(J/8-L C/(24a)),\qquad
 \dot K=-k^2(K/8+w L C/24).
\]
The zero-order terminal flux vanishes by continuum matching. The [independent rational calculation](killing_audit.py) propagates these derivatives over the three right layers, enclosing \(p\in[4.96421,4.96423]\) and \(r\in[14.64892,14.64895]\). It uses positive series at rational endpoints, with the remaining tail bounded by twice the first omitted term. The [diagnostic intervals](killing_audit_check.txt) exclude zero for both shifts. Run `python3 killing_audit.py` with assertions enabled.

For each left conductivity \(\alpha\), let \(z_N^\alpha\) be the homogeneous sequence started at \((1,0)\) on the full path, with terminal flux \(Z_N^\alpha\). The actual normalized reading is exactly
\[
 v_s^\alpha=2s\sqrt h\,[b_N-E_N z_N^\alpha/Z_N^\alpha].
\]
The first-order product convergence in the original construction applies to these homogeneous solutions, with positive limiting terminal fluxes. On the left interval their limits are \(\cosh(x\sqrt{(s+r)/\alpha})\). These functions cannot be proportional for the two conductivities. Thus the norm of \(\sqrt h(z_N^{1/2}/Z_N^{1/2}-z_N^2/Z_N^2)\) tends to a strictly positive finite value by Riemann sums. This proves the order of the vector separation.

## Sharp common residual

Define relative residual by \(\|(sI+A_N)x-su\|_2/s\). Since \(A_N\succeq0\), this dominates the Euclidean error of the reading. Half the vector separation therefore lower bounds the larger of the two residuals for any common vector.

For an upper bound disconnect the right block and solve it with zero fluxes at both ends, with the same raw forcing. Denote its first value by \(y\). The right terminal flux is affine in starting value with slope \(B_{s,N}\) tending to a strictly positive number. Thus \(y=1/(s+r)-E_N/B_{s,N}\). Scale the entire right solution by \(c=1/((s+r)y)=1+O(h^2)\), and concatenate it with the original constant plateau. Both matrices see the same zero interface flux. After normalization, the relative residual for either matrix is exactly \(\sqrt{2/3}\,|c-1|\), since two of the three forced layers have their right-hand side scaled. The residual vectors themselves coincide. This proves the upper bound without a claim about the cost of constructing or rounding such observations.

## Scope of the source assumption

A conservative endpoint result does not automatically extend to every volume source. For instance take a Neumann path in the continuum, with conductivity \(d\) on the right half and \(d\) or \(2d\) on the left. For shifts 1 and 2, restrict \(\cos(\pi x)\) to the right half and subtract its orthogonal projection on the span of \(\cosh(\sqrt{s/d}(1-x))\) for those shifts. Extend the remainder by zero. This source gives value zero at the left end of the disconnected right Neumann solve, by testing against the two homogeneous solutions. Extension by zero gives identical full readings.

As \(d\to\infty\) the span tends to \(\operatorname{span}\{1,(1-x)^2\}\) by taking a scaled difference. The first cosine projection stays nonzero. The larger conductivity strictly raises the first nonconstant eigenvalue by the Rayleigh principle and simplicity for the constant field. Hence the heat at time one differs for large fixed \(d\), after canceling the common constant mode. The difference is real analytic for \(d>0\) by the invertible two-function Gram matrix and the two semigroups \(e^{-dL}\) for fixed operators \(L\). Therefore it differs from zero also for some \(1/2<d<1\), placing both conductivities in \([1/2,2]\). Fix that source, add a constant for positivity and normalize. This observation changes the source and gives no counterexample for the endpoint or a prescribed single indicator with zero killing.
