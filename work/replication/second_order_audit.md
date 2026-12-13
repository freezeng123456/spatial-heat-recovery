# Independent check of the second scalar heat coefficient

**Verdict.** I obtain the same second coefficient as [the sharpened lower proof](two_layer_audit.md) and [the upper proof](log_gap_upper.md). The perturbation normalization in [the original proof, §2](two_layer.md) needs clarification below. With \(L=\log(1/\delta)\), \(\ell=\log L\), the result is
\[
 \log(E_\delta/\delta)
 =\frac{4}{\pi^2 T a_-}\ell^2
  -\frac{8}{\pi^2 T a_-}\ell\log\ell+O(\ell).
\]
The remainder absorbs \((\log\ell)^2\). No third coefficient follows. Here \(E_\delta\) is the supremum over known meshes of the minimax absolute error for the entire positive scalar record in the [fixed physical experiment](../../outputs/Renewal/fixed-path.md). The noise is bounded pointwise by \(\delta\) in the normalized scalar record, \(T>0\) is fixed, and \(0<a_-<a_+\) are fixed. Every face may vary. The bounds also hold for worst expected absolute error with a fixed adversarial record. They give no mesh threshold or finite-precision cost.

## Record slack and the moving background

Put \(\alpha=a_-^{-1/2}\), \(K=1+E_\delta/\delta\), and use the proposed \(p=\lfloor\alpha^2\ell/(\pi^2T)\rfloor\), \(q=3p+1\), \(a_2=a_-(1+1/p)^2\), \(a_1=a_2(q/(3p))^2\). Both backgrounds have margin at least \(c/p\) eventually. On the complement of constants the relative perturbation has norm at most \(\|g\|_\infty/a_-\) by the energy form. The [sector estimate](log_gap_lower.md) applies uniformly to the resulting bounded operator between half-powers. The resolvent remainders are quadratic uniformly on \(|\arg s|\le 2\pi/3\). Integrating against \(e^{Ts}ds/s\) on the radius-one arc and rays gives the same uniform order for heat.

For a nonzero direction \(g\) continuous separately on each closed layer, set
\[
 R_g=\max\{\|g\|_\infty,\delta^{-1/2}\|H'g\|_\infty\},
 \qquad \Delta a=c_0\sqrt\delta\,g/R_g.
\]
The phrase “at unit b norm” in the original proof must include both controls on \(g/R_g\). Setting the displayed graph sum norm equal to one would only give \(\|H'g\|_\infty\le 1\) and \(\|g\|_\infty\le\delta^{-1/2}\), insufficient for the stated step. With the normalization above, \(c_0\sqrt\delta=o(1/p)\) and the record gap is at most \((c_0+C c_0^2)\delta<2\delta\).

For each fixed pair of continuum fields the interpolation and energy argument in [§1](two_layer.md) gives pointwise convergence of scalar records on meshes divisible by four. Monotonicity, common endpoint values \(1/4,1\) and continuity of the compactified limit imply uniform convergence by partitioning its range. Heat convergence follows by the resolvent algebra on the compactified spectrum. Thus sufficiently fine common meshes allow the midpoint of the two discrete records to be fixed **before** random choices. The two output distributions coincide on that input, so the triangle inequality bounds the heat gap by twice the worst expected loss. Taking the mesh limit gives
\[
 |P'g|\le C K\sqrt\delta R_g
 \le C K(\sqrt\delta\|g\|_\infty+\|H'g\|_\infty).
\]
This step requires no convergence rate uniform in \(p\) or \(g\). A single graph extension on both layers gives one measure of norm \(\le CK\). The two kernel prefactors after changing coordinates are \(-4a_2/\sqrt{a_1}\) and \(-4a_1/\sqrt{a_2}\), uniformly separated from zero. The dual residual norm is therefore the claimed \(O(K\sqrt\delta)\) sum of real integral errors up to fixed factors.

## Poles, uniformity and translation

Use \(M=p+q\), \(h=3/(4q\sqrt{a_2})\), \(d=Mh\), \(b=(M-3)h\). Then \(ph\to\alpha/4\), \(d,b=\alpha+O(p^{-1})\), and \(\rho=1/(6p+1)\).

* For \(k=\sqrt s\ne0\), a zero of \(D(k)\) gives a nonzero homogeneous solution by matching value and flux of the two outer Neumann solutions. Integration by parts forces \(s\) onto the negative real axis. The determinant uses no division by either layer's interface value. Possible poles in a separately normalized Dirichlet solution do not enter. At zero \(D(k)=k+O(k^3)\). For real \(k\ge1\), \(D(k)\ge\sqrt{a_-}\sinh(dk)\). On \(|\Re z|\le(M-j)h-h/2\), derivatives of order \(m=0,1,2\) of \(F_j\) are bounded by \(Ck^m e^{-hk}\) for \(k\ge1\) and by \(C\) for \(0<k\le1\). Their suprema cost \(O(p^m)\). Endpoint shift atoms can be discarded on the open spatial intervals, since the record derivative vanishes at both shift endpoints after integration.
* On the inversion sector with \(|s|\ge R\), \(X=e^{-2hk}\) satisfies \(|X|^p\le e^{-ph\sqrt R}\). For \(U=X^M+\rho(X^p-X^q)\) the absolute monomial sum at \(|X|\) is bounded by \((1+2\rho)e^{-ph\sqrt R}<1/2\) for one fixed large \(R\). On the original real intervals the factor \(X^{M-j}\) absorbs the spatial exponential. Termwise inversion is justified on this contour. After inversion each index \(m\) in the \(n\)-th block satisfies \(nph\le mh\le(n+2)d\). On \(|\Re z|\le2\alpha\) either translated Gaussian, divided by \(e^{(\Im z)^2/T}\), has modulus at most \(Ce^{-c n^2}\). This dominates \(4(n+1)(1+2\rho)^n\) from the coefficients and the extra \(O(n+1)\) factor for one more differentiation on the real axis.
* Averaging at radius \(\delta^{1/4}\) costs at most \(CK(1+p)\delta^{1/4}\) in value. A difference quotient at step \(\delta^{1/8}\) then costs at most \(CKp^2\delta^{1/8}\) in derivative. The two displacements together are \(o(h)\). In the translation basis with \(n=2M-2\), division by \((X-1)^2\) gives coprime generators because \(\gcd(p,q)=1\). The smaller multiplier degree bounds exclude a nontrivial relation. Deleting the last two coefficient rows is injective since \(X^{n-2}(A+BX)\) has a double root at one only for \(A=B=0\). The resulting square integer determinant has modulus at least one. Every column, including a replacement target, has norm at most \(\sqrt6\). Cramer's rule therefore costs at most \((n-2)6^{(n-2)/2}\) in coefficient sum. The centered windows cover \(|x|\le(M-2)h\) and all measured centers have margin at least \(h\). Thus on \([-b,b]\) the translated derivative error is at most \(K\exp(Cp-L/8)\). The translation cost enters only on the real base.

## Phase selection and vertical comparison

After division by \(e^{v^2/T}\), the thermal derivative at \(iv\) equals \(4i/[(\sqrt{a_1}+\sqrt{a_2})^2\sqrt{\pi T}]\) times a sine series. Replacing \(U^n\) by \(X^{nM}\) costs at most \(2\rho n(1+2\rho)^{n-1}\) in coefficient sum before the common triple and block weight. Gaussian summability gives \(O(\rho)\) total error. Replacing the two displaced Gaussian weights by the central one costs \(O(h)\) by the summable Gaussian derivative bounds. Keeping the three phases exact leaves
\[
 -4\sin^2(hv/T)\,S(v)+O(1/p),\qquad
 S(v)=\sum_{m\ge1}m e^{-(md)^2/T}\sin(2mdv/T).
\]
These errors are uniform in real \(v\). Set \(\beta=\pi/(2b)\) and \(v_0=(\ell-\log\ell-B)/\beta\) for a fixed positive \(B\). Throughout \([v_0,v_0+\pi T/d]\),
\[
 hv/T=\frac{\alpha^2\ell}{2\pi Tp}+O((\log\ell+B+1)/\ell)
 \longrightarrow \pi/2 .
\]
On this full period, integration against the first sine gives \(\sup|S|\ge(\pi/4)e^{-d^2/T}\). Some \(v\) within a uniformly bounded displacement therefore gives normalized thermal magnitude \(\ge c>0\).

Let \(\kappa=\log K\). Only \(\kappa\le v_0^2/T\) needs comparison. For a sufficiently large fixed \(C\),
\[
 W=\log|e^{z^2/T}E_1'(z)|-\log(Cp)
 \le\psi(y)=(\kappa-y^2/T)_+,\qquad |\Re z|\le b.
\]
Indeed the normalized heat term is bounded and the normalized measure term costs \(O(pK e^{-y^2/T})\). On the base \(W\le-L/16\) since \(\kappa+Cp=O(\ell^2)\). The nonnegative harmonic extension \(H\) of \(\psi\) from both vertical sides has central kernel \((2b)^{-1}\operatorname{sech}(\beta(v-t))\) by the map \(e^{i\beta(z+b)}\). Its mass is one and its absolute first moment about \(v\) is uniformly bounded. Since \(\psi(t)\le2v|v-t|/T\) for \(v\ge v_0\), this gives \(H(iv)\le C_1v\).

The subharmonic function \(W-H+(L/16)e^{-\beta y}\cos(\beta x)\) is nonpositive on sides and bottom. On a top edge above \(\sqrt{T\kappa}\) its upper bound tends to zero as the edge recedes at fixed \(\delta\). Thus
\[
 W(iv)\le C_1v-\tfrac1{16}\ell e^{B-\beta(v-v_0)} .
\]
The bounded phase displacement permits one fixed \(B\) making the right side at most \(-\ell\) eventually. Consequently the normalized discrepancy is at most \(Cp e^{-\ell}=o(1)\). The surviving thermal signal forces \(CpK e^{-v^2/T}\ge c/2\). In either case \(\kappa\ge v_0^2/T-O(\log p)\). Replacing \(b\) by \(\alpha\) and dropping \(B\) costs \(O(\ell)\), and \(\log(K-1)=\kappa+o(1)\).

## Matching upper coefficient

In the [upper proof](log_gap_upper.md) the dimensionless parameter is \(\alpha/\sqrt T\). For the unrestricted class the cleared half-difference is \(F=hJ_aJ_b\). The face matrix \(DD^\top+w^2\Lambda\) has determinant zeros only for imaginary \(w\), by conjugation with \(\Lambda^{-1/2}\). Its cofactor formula cancels poles before the maximum principle and gives growth \(C(1+|w|)^4 e^{\tau |w|}\) with \(\tau=2\alpha/\sqrt T\). No one-sided determinant quotient is needed. On \(w=1+iy\) put \(P=\alpha|w|/\sqrt T\). The inverse shear product gives terminal norm \(\ge e^{-2P}\). In units of \(J_a\) its coordinates are \(P\) and \(1+Nw^2g^\top(I+w^2B_a)^{-1}g\) in the upper proof's notation. Since \(N\|g\|^2\le\alpha^2/T\) and \(|1+w^2x|\ge1/|w|\) for \(x\ge0\), both reciprocal determinants together cost \(O(1+|y|)\) in the logarithm uniformly in mesh size. Near-coincident poles cause no logarithmic loss.

For radius \(L\), the Poisson extension of the diameter excess contributes at most \(\tau+(2\tau/\pi)y\log(3L/y)\) at \(1+iy\), \(0<y\le L/3\), by \(|t|\le1+|t-1|\). The arc contributes \(O(y)\). Combining with the Gaussian inversion and \(y\log(\ell/y)\le\ell/e\) leaves
\[
 -L+O(\ell)-y^2+
 \left[(2\tau/\pi)(\ell-\log\ell)+O(1)\right]y .
\]
Completing the square gives \(\tau^2/\pi^2=4/(\pi^2 Ta_-)\) multiplying \((\ell-\log\ell)^2\). The inversion tail costs \(O(e^{-L^2/9})\) by the unit spectral masses. This matches the lower coefficient for the same scalar target and error model.
