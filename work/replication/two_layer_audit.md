# Independent check and a sharper two-layer lower bound

I find no obstruction to the leading constant in [the two-layer proof](two_layer.md). Under exactly its fixed-interval assumptions, the argument below also matches the second term of the [upper estimate](log_gap_upper.md). Put \(L=\log(1/\delta)\), \(\ell=\log L\), \(\alpha=a_-^{-1/2}\), and \(K=1+E_\delta/\delta\). Then
\[
 \log(E_\delta/\delta)\ \ge\
 \frac{4\alpha^2}{\pi^2T}(\ell-\log\ell)^2-O(\ell).
 \tag{A}
\]
The proof uses the supremum over meshes at each noise level. It gives no bound on how fine a mesh suffices. Arbitrary perturbations within the layers are essential.

## Checks on the original proof

* Sampling traces of the two backgrounds at a jump can use either side. The coefficient on the strip between cell centers then converges almost everywhere as required. Compactified uniform convergence of scalar records follows by a finite partition with small changes of the continuous limiting record and monotonicity in the shift. The zero-frequency value is \(4r^2=r\) for \(r=1/4\). With strict slack one common midpoint record works on the same finite mesh for both fields. Conditional on this record the algorithm has the same output law for both fields, so the expected absolute losses add to at least their heat gap for every randomized procedure. All queried shifts and internal random choices may be adaptive.
* The left and right optical Jacobians give the factors \(-4a_2/\sqrt{a_1}\) and \(-4a_1/\sqrt{a_2}\), respectively. Both are independent of s and bounded away from zero. A single graph extension for both perturbations is necessary. The record derivative goes to zero at both frequency endpoints by bounded convergence in the spatial integral. The value of the large-frequency kernel at the interface has no effect on the pairing. On a sufficiently large inversion contour the spatial kernels are bounded on their own real intervals, proving the interchange with the heat integral there.
* In the translation step let \(n=2(p+q)-2\). Removing the final two coefficient rows from the degree-\((n-1)\) polynomial vectors is injective on the subspace divisible by \((X-1)^2\), since a polynomial supported in those two rows cannot have a double root at one unless zero. The displayed basis in the original proof is independent by coprimality after division. Hence the truncated matrix is square and has nonzero integer determinant. Each column has norm at most \(\sqrt6\), as does each truncated target. Cramer's rule and Hadamard's inequality bound the sum of the absolute translation coefficients by \((n-2)6^{(n-2)/2}\). The windows in fact cover \(|x|\le(M-2)h\). Their translated centers remain at least h away from each endpoint of the measured intervals. I retain \(b=(M-3)h\) below.
* If a common divisor exceeds one, the second differences cannot span the target used in the proof, due to the extra common roots of unity. In particular the homogeneous ratio \(1:3\) cannot be refined by multiplying both integers. Allowing an arbitrarily small contrast between the layers removes this obstruction. In the degenerate class \(a_-=a_+\) the field is known and the result does not apply.

## Uniform estimates when the two layers approach a constant

Keep the notation \(F_j,F_j^T,E_j,D,M\) from the original proof. For small enough noise take
\[
 p=\left\lfloor\frac{\alpha^2\ell}{\pi^2T}\right\rfloor,\qquad
 q=3p+1,\quad a_2=a_-(1+1/p)^2,\quad a_1=a_2(q/(3p))^2.
\]
Both conductivities are interior, with distance at least \(c/p\) from the ends of the admissible range. With \(h=3/(4q\sqrt{a_2})\) we have \(ph\to\alpha/4\), \(d=Mh=\alpha+O(1/p)\), \(b=d-3h=\alpha+O(1/p)\) and \(\rho=1/(6p+1)\).

The form perturbation and graph extension constants can be held fixed. The sector norm of the relative perturbation is controlled by \(a_-^{-1}\), and \(c_0\sqrt\delta\ll p^{-1}\) fits within the admissible interval for any fixed sufficiently small \(c_0\). At each \(\delta\) the continuum-to-mesh transfer only needs strict slack. Consequently the measure norm is at most \(CK\) and the real \(L^1\) error in (2) of the original proof is at most \(CK\sqrt\delta\), with C independent of p.

For \(k=\sqrt s>0\) real and \(j=1,p,q\), on the closed strip \(|\Re z|\le (M-j)h-h/2\) one has
\[
 |\partial_z^m F_j(z;s)|\le C p^m,\qquad m=0,1,2 .
 \tag{B}
\]
For \(k\le1\), use \(D(k)\ge c k\), \(\sinh(jhk)=O(k)\) and the boundedness of the complex hyperbolic functions on bounded real parts. For \(k\ge1\), \(D(k)\ge c e^{dk}\) since both optical lengths are bounded below. The remaining bound is \(C k^m e^{-hk}\).

The Gaussian series for the heat kernels has uniform bounds as well. Write
\[
 U=X^M+\rho(X^p-X^q),\qquad
 (1-U)^{-2}=\sum_{n\ge0}(n+1)U^n .
\]
In the series for \(\sinh^2(jhk)/D(k)^2\), the block \(X^{M-j}(1-X^j)^2 U^n\) has coefficient absolute sum at most \(4(1+2\rho)^n\) and indices m satisfying \(np\le m\le(n+2)M\). For \(|\Re z|\le 2\alpha\),
\[
 e^{-(\Im z)^2/T}|e^{-(mh\pm z)^2/T}|
 \le C e^{-c n^2}.
\]
Thus \(|(F_j^T)'(z)|\le C e^{(\Im z)^2/T}\) uniformly on these strips, and its second derivative on their real bases is bounded by a constant, since differentiation introduces at most \(C(n+1)\) there. The expansion can first be inverted termwise on a large sector contour where \(|U|<1\) with absolute summability of the expanded monomials. The preceding Gaussian bounds control the continuation.

On the measured real intervals with margin h, average the \(L^1\) error over radii \(\delta^{1/4}\), then use a difference quotient of step \(\delta^{1/8}\). Both displacements fit inside a margin \(h/2\) in total. By (B) and the heat bounds the derivative errors are at most \(Cp^2 K\delta^{1/8}\). The translation coefficient estimate gives
\[
 |E_1'(x)|\le K\exp(Cp-L/8),\qquad |x|\le b .
 \tag{C}
\]

## A signal over a bounded range of heights

For \(j=1\) the normalized derivative at \(iv\) is \(iA_p S_p(v)\), where the normalizer is \(e^{-v^2/T}\), \(A_p=4/((\sqrt{a_1}+\sqrt{a_2})^2\sqrt{\pi T})\) and \(S_p\) is the Gaussian-weighted sine series from the blocks just described, without the prefactor. Uniformly for all real v,
\[
 S_p(v)=-4\sin^2(hv/T)
   \sum_{m\ge1} m e^{-(md)^2/T}\sin(2mdv/T)+O(p^{-1}).
 \tag{D}
\]
Indeed replacing \(U^n\) by \(X^{nM}\) changes its coefficient vector in absolute sum by at most \(2\rho n(1+2\rho)^{n-1}\) for \(n\ge1\). The Gaussian block bounds make the summed change \(O(\rho)\). In each resulting triple of terms centered on \(mM=(n+1)M\), replacing the weights at \(md\pm h\) by the weight at \(md\) costs \(O(h)\) in total by the Gaussian derivative bound. The three sine terms then combine exactly as in (D).

Fix a constant B, to be chosen large independently of \(\ell\). Define
\[
 \beta=\pi/(2b),\qquad
 v_0=\beta^{-1}(\ell-\log\ell-B).
\]
Throughout \(v_0\le v\le v_0+\pi T/d\) we have \(hv/T\to\pi/2\) by the chosen p. The sum on the right of (D) runs through a full period there. Its first sine coefficient \(e^{-d^2/T}\) stays bounded below, so the supremum of its modulus does too. There is a v in this interval with
\[
 e^{-v^2/T}|(F_1^T)'(iv)|\ge c>0 .
 \tag{E}
\]
Using periodicity of the original series alone would cost a displacement of order \(p\), too large for this argument.

## A sharper harmonic comparison

Let \(\kappa=\log K\). If \(\kappa>v_0^2/T\) we already have (A). Otherwise \(\kappa=O(\ell^2)\). On \(|\Re z|\le b\), \(z=x+iy\), (B) and the Gaussian bound imply
\[
 W(z)=\log|e^{z^2/T}E_1'(z)|-\log(Cp)
 \le \psi(y),\qquad \psi(y)=(\kappa-y^2/T)_+ .
\]
Here C is a sufficiently large fixed constant. On the real base, (C) gives \(W\le-L/16\) for large L.

Let H be the nonnegative bounded harmonic extension of \(\psi\) from both sides of the full vertical strip. At the center its value is
\[
 H(iv)=\frac{1}{2b}\int_{\mathbb R}
    \operatorname{sech}(\beta(v-t))\psi(t)\,dt .
\]
This is the half-plane Poisson formula after the map \(z\mapsto e^{i\beta(z+b)}\), combining both real half-axes of the image. At every \(v\ge v_0\), \(\psi(t)\le 2v|v-t|/T\), so \(H(iv)\le C_1 v\) uniformly in p. Apply the maximum principle to the subharmonic function
\[
 W(z)-H(z)+(L/16)e^{-\beta y}\cos(\beta x)
\]
on the upper half-strip. Its sides and bottom have nonpositive upper bounds, and the top discrepancy tends to zero on rectangles of increasing height because \(\psi\) vanishes high enough. Hence at the point of (E),
\[
 W(iv)\le C_1v-\frac{\ell}{16}e^{B-\beta(v-v_0)}.
\]
The displacement \(v-v_0\) and \(\beta\) are uniformly bounded. Choose B once large enough that this upper bound is at most \(-\ell\) for large \(\ell\). Thus the normalized derivative discrepancy tends to zero. By (E) and (B), \(CpK e^{-v^2/T}\ge c/2\), giving \(\kappa\ge v_0^2/T-O(\log p)\). Expanding \(v_0\) with \(b=\alpha+O(1/\ell)\) proves (A), since \(K\to\infty\) and \(\log(K-1)=\log K+o(1)\).

The improvement uses the decay of the normalized measure term high on the strip. A height-independent bound \(O(K)\) along the sides loses an extra multiple of \(\ell\log\ell\) in the resulting logarithm.
