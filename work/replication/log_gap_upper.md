# Quantitative upper bound with scalar observations on an insulated interval

In the [fixed physical experiment](../../outputs/Renewal/fixed-path.md), let
\(H_a(s)=u^\top s(sI+A)^{-1}u\), \(P(a)=u^\top e^{-TA}u\).
A scalar reading at \(s>0\) has arbitrary additive error of modulus at most \(\delta\).
Write \(L=\log(1/\delta)\), \(\ell=\log L\), \(\alpha=(Ta_-)^{-1/2}\).
For the full record, and also for a prescribed design of \(O(L)\) readings, the worst absolute error of the midpoint of the feasible heat range satisfies
\[
 E_\delta\ \le\
 \delta\exp\left\{\frac{4d^2}{\pi^2Ta_-}(\ell-\log\ell)^2+O(\ell)\right\}. \tag{1}
\]
The bound is uniform over mesh sizes. In the general case \(d=1\). If all faces strictly left of the jump \(r=1/4\) are known, \(d=1-r\). If all faces strictly right of it are known, \(d=r\). The jump face itself may vary in each case. The [one-sided lower argument](log_gap_lower.md) explains the role of the longer side. Knowing the source location alone does not authorize the one-sided reduction.

A smaller design using \((1/2+o(1))L/\log\ell\) readings retains the leading coefficient in (1), with exponent \((4d^2/(\pi^2Ta_-)+o(1))\ell^2\). These are information bounds in exact arithmetic. The designs require no knowledge of the unknown field. Neither the weighted interpolation design nor the feasible midpoint is asserted to be cheap to compute.

## Removing the poles

For a pair of fields consistent with the same readings let
\[
 h(w)=\tfrac12[H_a(w^2/T)-H_b(w^2/T)].
\]
In particular \(|h|\le\delta\) on the queried real arguments and their negatives. The origin has \(h(0)=0\), since the two constant modes are the same. Write \(m=rN,\ K=DD^\top\), \(\Lambda_a=\operatorname{diag}(1/(TN^2a_i))\). For any consecutive subpath of \(n\) cells, let
\[
 J_{a,n}(w)=\det(K_{n-1}+w^2\Lambda_{a,n})/n ,
\]
where \(K_{n-1}\) has diagonal 2 and adjacent entries \(-1\), and \(\Lambda_{a,n}\) uses its internal faces. \(J_{a,1}=1\). On the whole path abbreviate \(J_{a,N}=J_a\). By the nonzero spectrum of a rectangular product,
\[
 J_{a,n}(w)=\prod_{j=1}^{n-1}\left(1+\frac{w^2}{T\lambda_{a,n,j}}\right),
\]
where the Neumann subpath retains the original scaling \(N^2\). For all complex \(w\),
\[
 |J_{a,n}(w)|\le J_{a,n}(|w|)\le
 \frac{\sinh(n\kappa)}{n\sinh\kappa}\le e^{\alpha n|w|/N},
 \qquad \kappa=2\operatorname{arsinh}(\alpha |w|/(2N)).
 \tag{2}
\]
The middle comparison follows from monotonicity of the positive determinant in the diagonal entries and the constant-diagonal continuant recurrence. The hyperbolic quotient is the mean of \(n\) exponentials with exponents at most \((n-1)\kappa\).

Set \(Q_a=J_a\) for unrestricted fields. In the known-left case put \(Q_a=J_a/J_{a,m}\), using the left subpath. In the known-right case divide by the determinant of the right subpath. Define \(Q_b\) in the same manner. With \(\tau=2\alpha d\), the function \(F=hQ_aQ_b\) is an even polynomial in \(w\) satisfying
\[
 |F(w)|\le C(1+|w|)^4 e^{\tau |w|},\qquad
 |F(t)|\le C(1+|t|)^4 e^{\tau |t|}\delta
 \quad\text{at queried real }t. \tag{3}
\]
Here and below constants may depend on \(T,a_-,a_+\).

To verify the complex estimate, denote \(R_a=(K+w^2\Lambda_a)^{-1}\). Since \(Du=(2/\sqrt N)e_m\), the resolvent identity gives
\[
 H_a(w^2/T)=1-\tfrac4N(R_a)_{mm},\qquad
 h(w)=\tfrac{2w^2}{N}\sum_i(\Lambda_a-\Lambda_b)_{ii}(R_a)_{mi}(R_b)_{im}.
\]
Cofactor expansion for \(i\ge m\) gives
\[
 J_a(R_a)_{mi}=\frac{m(N-i)}{N}J_{a,m}J_{a,N-i}
\]
with the leftmost \(m\) and rightmost \(N-i\) cells respectively. For \(i\le m\) interchange \(i,m\) in this formula. Thus \(Q_a(R_a)_{mi}\) is a polynomial bounded by \(N e^{\alpha d|w|}\) whenever the corresponding summand can be nonzero. Indeed for \(i\ge m\) the left factor cancels in the known-left case, and reflection gives the other case. Summing with \(|(\Lambda_a-\Lambda_b)_{ii}|\le\alpha^2/N^2\) proves the first bound.

For the real estimate, (2) suffices when \(d=1\). In the known-left case \(J_a(t)/J_{a,m}(t)\) is at most \((1+\alpha^2 t^2)e^{\alpha(1-r)|t|}\). To see it, split off face \(m\) by Schur complementation. With \(M=N-m\), and \(R_L,R_R\) the two side inverses excluding \(m\),
\[
 \frac{J_a(t)}{J_{a,m}(t)}
 =\frac{m M}{N} J_{a,M}(t)
 \left[t^2(\Lambda_a)_{mm}
   +1-(R_L)_{\rm end,end}+1-(R_R)_{\rm start,start}\right].
\]
On an \(n\)-cell side the endpoint inverse entry at zero is \(1-1/n\), and its decrease is at most \(t^2(n-1)\alpha^2/N^2\). This follows by the resolvent identity, since the endpoint column at zero has all entries between zero and one and the perturbed column decreases componentwise. For an empty side matrix use endpoint entry zero. Apply (2) to the remaining side determinant. Reflection proves the known-right case. This establishes (3).

## Quantitative control of the denominator

On \(w=1+iy\), each \(1/Q_a(w)\) has modulus at most \(C e^{C|y|}\), uniformly in the field and mesh. Here is a direct proof that avoids any eigenvalue spacing condition. Shoot the recurrence
\[
 v_0=0,\quad v_1=1,\quad
 v_{j+1}=(2+w^2(\Lambda_a)_{jj})v_j-v_{j-1}.
\]
Then \(v_N=NJ_a(w)\). Set \(p=\alpha|w|\). On vectors \((p v_j/N,v_j-v_{j-1})\), one step first adds \(w^2(\Lambda_a)_{jj}N/p\) times the first coordinate to the second and then \(p/N\) times the new second coordinate to the first. Both shears and their inverses have norm at most \(1+p/N\). Thus the terminal vector has norm at least \(e^{-2p}\).

By cofactors \(v_{N-1}/v_N=(R_a)_{N-1,N-1}\). For \(e=e_{N-1}\), \(g=\Lambda_a^{1/2}K^{-1}e\), \(B=\Lambda_a^{1/2}K^{-1}\Lambda_a^{1/2}\),
\[
 1-e^\top R_a e=1/N+w^2g^\top(I+w^2B)^{-1}g .
\]
We have \(\|g\|^2\le\alpha^2/N\) and \(|1+w^2 x|\ge |w|\Re(1/w+wx)\ge1/|w|\) for \(x\ge0\). Hence
\[
 e^{-2p}\le |J_a(w)|\,(p+1+\alpha^2 |w|^3).
\]
Any additional determinant in \(1/Q_a\) is bounded by (2), proving the assertion.

## Continuation from real data and heat inversion

Suppose on \([-R,R]\) the second bound in (3) holds with an extra factor \(B_L\ge1\) whose logarithm is \(O(\ell)\). For the whole record take \(R=L\), \(B_L=1\). The finite designs below have \(R\le L\), \(R/\sqrt L\to\infty\). By the subharmonic maximum principle in the upper half disk, for \(w=1+iy,\ 0<y\le R/3\),
\[
 \log |F(w)|\le
 -L+O(\ell)+\frac{2\tau}{\pi}y\log(3R/y)+C(1+L/R)y.       \tag{4}
\]
In detail, take boundary baseline \(-L+\log(C B_L(1+R)^4)\). Majorize the extra \(\tau |t|\) on the diameter by its nonnegative Poisson extension from the real interval, zero off the interval. Its value divided by \(\tau\) is bounded by
\[
 1+\frac{y}{\pi}\log(1+(R+1)^2/y^2)
 \le 1+\frac{2y}{\pi}\log(3R/y).
\]
This follows by \(|t|\le1+|t-1|\). On the semicircle add \((L+\tau R)\) times its harmonic measure, which equals \((2/\pi)\arg[(R+w)/(R-w)]\) and is at most \(C y/R\) at the point considered. The first estimate in (3) covers that boundary. Reflection gives the lower half. Endpoint values at the two corners do not affect the majorant.

The exact inversion is
\[
 \tfrac12(P(a)-P(b))=\frac1{\pi i}
    \int_{1-i\infty}^{1+i\infty} e^{w^2}\,\frac{h(w)}{w}\,dw.       \tag{5}
\]
For one mode \(x=T\lambda\), write \(w/(w^2+x)\) as the mean of \(1/(w\pm i\sqrt x)\). Laplace expansion of each factor followed by the Gaussian integral gives \(\pi^{-1/2}\int_0^\infty e^{-t^2/4}\cos(t\sqrt x)\,dt=e^{-x}\). This also gives \(|h(w)/w|\le1\) on the line by the partial fractions and unit spectral mass of each source. The tail \(|y|>R/3\) therefore costs \(O(e^{-R^2/9})\).

For \(R=L\), combine (4) with the denominator estimate and \(|e^{w^2}|=e^{1-y^2}\). Use
\[
 y\log(3L/y)=y(\ell-\log\ell+\log3)+y\log(\ell/y),
 \qquad y\log(\ell/y)\le \ell/e.
\]
Completing the square in \(-y^2+[(2\tau/\pi)(\ell-\log\ell)+O(1)]y\) and integrating gives (1), since \(\tau^2/\pi^2=4d^2/(\pi^2Ta_-)\). For \(R\le L\) with \(L/R=o(\ell)\), the same bound with extra \(O(L/R)y\) in the exponent retains the leading coefficient. Every pair consistent with a record obeys the half-gap bound, so the midpoint claim follows.

## A finite real design

Let \(z=w^2\), \(f(z)=F(w)\). Choose \(k\) nodes \(z_j\) in \([0,R^2]\) maximizing
\[
 \prod_{i<j}|z_i-z_j|\prod_j W(z_j),
 \qquad W(z)=e^{-\tau\sqrt z}(1+\sqrt z)^{-4} .
\]
Such distinct nodes exist by compactness and positivity at one distinct configuration. Query \(s_j=z_j/T\) for positive nodes, using the known \(f(0)=0\) at zero. The sites are fixed before observing any data. Replacing one node by \(z\) in the maximum proves
\[
 |\ell_j(z)|W(z)\le W(z_j)
 \quad(0\le z\le R^2)
\]
for the cardinal polynomials. The interpolant is thus bounded on the whole interval by \(Ck\delta/W(z)\). This argument bounds an auxiliary difference polynomial for each pair. The observer need not know \(Q_a,Q_b\).

On the circle \(|\zeta|=S^2\), \(S^2\ge2R^2\), the contour formula for the interpolation remainder gives the bound
\[
 2C(1+S)^4 e^{\tau S}
       \left(\frac{R^2}{S^2-R^2}\right)^k.                  \tag{6}
\]
Indeed each numerator distance to a node is at most \(R^2\), each denominator distance at least \(S^2-R^2\), and the contour length factor after normalization is at most two. Take \(R=L,\ S=2L,\ k=\lceil (2+2\tau)L/\log 3\rceil\). Then (6) is at most \(\delta\) for large \(L\) and the extra real-axis factor in (4) is \(O(k+1)\).

For the smaller design choose
\[
 R=L(\log\ell)/\ell,\qquad S=L/\log\ell,\qquad
 k=\left\lceil\frac{L+\tau S+10\ell}{\log(S^2/R^2-1)}\right\rceil .
\]
Here \(L/R=o(\ell)\), \(\log(S^2/R^2-1)=2\log\ell-4\log\log\ell+o(1)\), and (6) is again at most \(\delta\) eventually. This proves the stated \((1/2+o(1))L/\log\ell\) sufficient count. No claim of optimality of that count is needed.
