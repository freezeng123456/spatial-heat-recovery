# Independent audit of the scalar heat upper bound

**Verdict.** The argument in [log_gap_upper.md](log_gap_upper.md) passes for the [fixed experiment](../../outputs/Renewal/fixed-path.md). In particular, the upper coefficient \(4/(\pi^2 T a_-)\) holds with arbitrary face-to-face variations even on sequences \(N\gg L\), with no restriction on how fast \(N\) grows. This is a limsup assertion for the unrestricted field class. Establishing equality requires an independent lower bound. The two reduced lengths require the stated common coefficients on one side.

This check uses the uniform mesh, known conservative Neumann operator form, known \(N\), fixed \(T>0\), fixed positive ellipticity bounds and the indicated block source. The observation error is absolute for \(H(s)=u^\top s(sI+A)^{-1}u\). I checked the argument analytically with \(L=\log(1/\delta)\), \(\ell=\log L\), \(\alpha=(Ta_-)^{-1/2}\), \(d\in\{1,1-r,r\}\), \(\tau=2\alpha d\).

## Clearing poles without growing with the number of faces

With \(D\) the unscaled difference, \(K=DD^\top\), \(\Lambda_{ii}=(TN^2a_i)^{-1}\), write \(R=(K+w^2\Lambda)^{-1}\). Direct multiplication gives \(s(sI+A)^{-1}=I-D^\top R D\) at \(s=w^2/T\). Hence
\[
 h=\tfrac12(H_a-H_b)
 =\frac{2w^2}{N}\sum_i(\Lambda_a-\Lambda_b)_{ii}(R_a)_{mi}(R_b)_{im}.
\]
This sign also agrees with the decrease of \(H\) upon increasing conductivity. The continuant of \(n-1\) unperturbed rows is \(n\). Thus \(J_n=\det(K_{n-1}+w^2\Lambda_n)/n\) has \(J_n(0)=1\). Conjugating by \(\Lambda_n^{-1/2}\) gives the claimed positive spectral product and puts all zeros on the imaginary axis. For modulus bounds use that product followed by monotonicity at real \(|w|\). The constant diagonal continuant gives
\[
 |J_n(w)|\le \frac1n\sum_{j=0}^{n-1}e^{(n-1-2j)\kappa}
 \le e^{\alpha (n-1)|w|/N},
 \qquad \kappa=2\operatorname{arsinh}(\alpha |w|/(2N)).
\]

For \(i\ge m\), deleting the appropriate row and column leaves the two outer continuants and the intervening product of unit off-diagonal magnitudes. This gives \(J_N R_{mi}=m(N-i) J_m J_{N-i}/N\). For \(i\le m\) the lengths are \(i,N-m\). In the known-left case only \(i\ge m\) contribute, and the common left continuant divides each cofactor. The right case follows by reflection. Consequently each \(Q R_{mi}\) that contributes extends as a polynomial of modulus at most \(N e^{\alpha d|w|}\). The quotients \(Q\) themselves can have poles, which causes no problem after this cancellation. In particular the entire extension satisfies
\[
 |F|=|hQ_a Q_b|
 \le \frac{2|w|^2}{N}(N-1)\frac{\alpha^2}{N^2}N^2e^{\tau |w|}
 \le 2\alpha^2|w|^2e^{\tau |w|}.
\]
The \(N\) factors must cancel here before the logarithmic estimate.

For a real \(t\), the Schur complement after deleting face \(m\) starts at \(1/m+1/(N-m)\). Its increase is at most
\[
 \alpha^2 t^2 \big[1+(m-1)+(N-m-1)\big]/N^2.
\]
Indeed the inverse endpoint column at zero has entries in \([0,1]\), and the new column lies below it by positivity and the resolvent identity. The same estimate includes an empty left block at \(N=4\). Multiplication by \(m(N-m)/N\) gives at most \(1+\alpha^2t^2/4\), so the one-sided real-axis estimate has no omitted mesh factor either.

## Denominator on the inversion line

On \(w=1+iy\) let \(p=\alpha|w|\) and \(z_j=(pv_j/N,v_j-v_{j-1})^\top\), where \(v_0=0,v_1=1\). The determinant recurrence gives
\[
 z_{j+1}=
 \begin{pmatrix}1&p/N\\0&1\end{pmatrix}
 \begin{pmatrix}1&0\\w^2\Lambda_{jj}N/p&1\end{pmatrix} z_j.
\]
Both inverse shear norms are at most \(1+p/N\). Since \(\|z_1\|\ge1\), this yields \(\|z_N\|\ge(1+p/N)^{-2(N-1)}\ge e^{-2p}\) without assuming \(p/N\) small. It remains critical to control the second component in units of \(J_N\), since bounding it in units of \(v_N=NJ_N\) would introduce a mesh loss.

The endpoint cofactor equals \(v_{N-1}/v_N=e^\top R e\), where \(e=e_{N-1}\). Put \(g=\Lambda^{1/2}K^{-1}e\) and \(B=\Lambda^{1/2}K^{-1}\Lambda^{1/2}\). Substitution of the resolvent identity gives exactly
\[
 z_N=J_N(w)
 \begin{pmatrix}p\\1+Nw^2 g^\top(I+w^2 B)^{-1}g\end{pmatrix}.
\]
Here \((K^{-1}e)_j=j/N\), so \(N\|g\|^2\le\alpha^2\). For \(x\ge0\),
\(|1+w^2x|\ge |w|\Re(1/w+wx)\ge1/|w|\). Therefore
\[
 |J_N(w)|^{-1}\le e^{2p}(p+1+\alpha^2|w|^3).
\]
In \(1/Q\), a subpath determinant only multiplies this bound by at most \(e^p\). No eigenvalue gap estimate or regularity of the conductivities is needed. All denominator contributions to the logarithm are \(O(1+|y|)\).

## Continuation coefficient and inversion

Subtract the diameter baseline \(-L+\log(C B_L(1+R)^4)\), where \(B_L\) is the interpolation loss. The real-axis excess is at most \(\tau|t|\). Its nonnegative Poisson extension from \([-R,R]\), divided by \(\tau\), is bounded at \(1+iy\) by
\[
 1+\frac y{2\pi}
 \left[\log(1+(R-1)^2/y^2)+\log(1+(R+1)^2/y^2)\right]
 \le 1+\frac{2y}{\pi}\log(3R/y).
\]
The last inequality holds for \(R\ge2,\ 0<y\le R/3\). The map \((R+w)/(R-w)\) sends the upper half disk to the first quadrant. The arc has harmonic measure
\[
 \frac2\pi\arctan\frac{2Ry}{R^2-1-y^2}=O(y/R)
\]
in this range. The extra boundary cost \(L+\tau R\) there thus adds \(O((1+L/R)y)\). Bounded boundary discrepancies at the two corners do not affect harmonic measure. These calculations give the coefficient \(2\tau/\pi\) multiplying \(y\log(3R/y)\) in the log estimate.

For \(x=T\lambda\), the Laplace representation of \(w/(w^2+x)\) uses \(e^{-wt}\cos(t\sqrt x)\). Integrating against \(e^{w^2}dw/(\pi i)\) on the vertical line leaves \(\pi^{-1/2}e^{-t^2/4}dt\), so the inversion factor is correct even for \(x=0\). Partial fractions give \(|h/w|\le1\) and the omitted tail is \(O(e^{-R^2/9})\). For \(R=L\), use \(y\log(\ell/y)\le \ell/e\). The remaining Gaussian has linear coefficient
\[
 b=(2\tau/\pi)(\ell-\log\ell)+O(1).
\]
Its integral costs at most \(\sqrt\pi\,e^{b^2/4}\). Hence the exponent over \(\delta\) is bounded by \((\tau^2/\pi^2)(\ell-\log\ell)^2+O(\ell)\). This also bounds midpoint error because \(h\) is the half-difference. If \(L/R=o(\ell)\) and \(R\le L\), the same argument gives the leading coefficient alone.

## Number of readings and precision

The objective with one weight \(W\) per node gives \(|\ell_j(z)|W(z)\le W(z_j)\) directly by replacing node \(j\). Its smallest node is zero because moving a positive minimum to zero increases all its separations and its weight. There are therefore \(k-1\) positive readings for an exact maximizer, since \(F(0)=0\) is known. The interpolation argument is pairwise and does not require observing \(F\). Even a configuration achieving half the maximum gives the same asymptotic result with \(2k\) replacing \(k\) in the interpolation loss.

On the circle of radius \(S^2\) in the squared variable, the remainder factor is at most \(2C(1+S)^4 e^{\tau S}(S^2/R^2-1)^{-k}\). For \(R=L,\ S=2L\), the proposed \(k\) leaves \(O(L^4 e^{-2L})\), below \(\delta\). For the smaller design,
\[
 L/R=\ell/\log\ell,\quad S/L=1/\log\ell,\quad
 \log(S^2/R^2-1)=2\log\ell-4\log\log\ell+o(1).
\]
The numerator in the proposed ceiling is \(L(1+o(1))\) and the remainder is \(O(e^{-L-6\ell})\). In both cases \(\log(k+1)=O(\ell)\) and \(R^2/L\to\infty\). This verifies the smaller sufficient count \((1/2+o(1))L/\log\ell\). The asymptotics do not assert that these parameters work at moderate noise levels.

This is an information bound under the stated scalar error model. It does not price locating the nodes, specifying the shifts, obtaining or certifying noisy solves, or computing the feasible heat range. It supplies no runtime comparison or finite-precision stability theorem for an implementation.
