# How many real scalar shifts are necessary on the fixed interval?

Use the [insulated path, fixed source and scalar heat target](../../outputs/Renewal/fixed-path.md), with \(0<a_-<a_+\) and \(T>0\). Write \(L=\log(1/\delta)\), \(\ell=\log L\). Suppose that for every mesh, at most n positive shifts give worst absolute error at most
\[
                   \delta W,\qquad 1\le W\le\exp(C_0\ell^2)              \tag{1}
\]
under arbitrary additive scalar errors bounded by \(\delta\), with \(C_0\) fixed. Then
\[
               n\ \ge\ \frac{L}{2(\log\ell+O(1))}.                     \tag{2}
\]
In particular \(o(L/\log\log L)\) shifts cannot work. The [finite design](log_gap_upper.md) needs only \((1/2+o(1))L/\log\ell\) to attain the sharp leading log-error coefficient. Thus its leading count constant is optimal, even if one allows any fixed larger coefficient in the loss exponent. This does not establish the count required for the sharp second term of the error.

The lower bound allows the sites to depend on the mesh and even to be selected deterministically from earlier readings. A randomized final estimate with worst expected absolute loss is allowed. The proof does not cover randomized site selection. It already works with a known homogeneous left side and small right-side perturbations of a single fixed interior constant. The limit takes a supremum over meshes at each noise level. All observations are real and scalar.

Two details matter. Linearizing an arbitrary physical perturbation only to second order would lose a factor of two in (2). We instead prescribe the exact numerator of the response difference. The second ingredient is a frequency-independent extrapolation inequality for exponential sums.

## 1. An exact local choice of conductivity

Work on the continuum unit interval, with \(r=1/4,\ d=1-r\), and let \(a\in(a_-,a_+)\) be the homogeneous background. Keep the physical conductivity a on the left. On the right use a coordinate t increasing from the insulated right end toward the source boundary. For a real continuous function q on \([0,d]\) of sufficiently small sup norm set
\[
 h(t)=-\int_t^d q(u)\,du,\quad \rho=e^{2h},\quad
 x=1-\int_0^t\rho(u)\,du,\quad a_{\rm phys}(x)=a\rho(t)^2 .
\]
We will impose \(\int_0^d\rho=d\) exactly. Then the source and sensor stay fixed, the conductivity agrees at the interface and ellipticity holds for all sufficiently small q.

Write \(k=\sqrt{s/a}\). The right homogeneous resolvent equation becomes \((\rho v')'=k^2\rho v\). For the solution normalized by
\(B=(e^h v,e^h v'/k)^\top,\ B(0)=(1,0)^\top\), one has
\[
 B'=(kX+qZ)B,\qquad
 X=\begin{pmatrix}0&1\\1&0\end{pmatrix},\quad
 Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}.
\]
Put \(B_j=B_j(d)\). Since \(Ze^{uX}=e^{-uX}Z\), the ordered integral expansion for B consists of its free term \((\cosh kd,\sinh kd)^\top\) and, for each \(j\ge1\), the term
\[
 \int_{0<t_1<\cdots<t_j<d}
 \left(\prod_{i=1}^j q(t_i)\right)
 \binom{\cosh(k(d-2\tau))}{\sinh(k(d-2\tau))}\,dt_1\cdots dt_j ,
 \qquad \tau=t_j-t_{j-1}+\cdots+(-1)^{j-1}t_1 .
\]
Here \(0\le \tau\le d\). Pushing these scalar products forward under \(\tau\) and adding gives a density \(\beta\) such that
\[
 B_2\cosh(kd)-B_1\sinh(kd)
          =-\int_0^d\beta(t)\sinh(2kt)\,dt .                           \tag{3}
\]
The first density is q itself. Each other density is a continuous homogeneous polynomial of degree j in q with sup norm at most \(d^{j-1}\|q\|_\infty^j/(j-1)!\). Indeed, integrate out \(t_j\) at fixed \(\tau\), with unit Jacobian. The remaining simplex has the indicated volume bound. Moving constraints converge almost everywhere under changes of \(\tau\), except for a constraint independent of all remaining variables when \(j=2\), where \(t_2>t_1\) reduces to \(\tau>0\). Use the one-sided continuous values at the endpoints. These formulas also give bounded multilinear maps by replacing the factors q separately. Thus \(q\mapsto\beta\) is analytic on the complex Banach space \(C[0,d]\) with derivative the identity at zero. The local analytic inverse maps real functions to real ones and has \(\|q\|_\infty\le C\|\beta\|_\infty\) in a fixed small ball.

At \(k=0\), \(v(t)=e^{-h(0)}\), so the coefficient of k in the left side of (3) is \(e^{-h(0)}(\int_0^d\rho-d)\), by integration of the right equation. Hence the length condition is precisely
\[
                             \int_0^d t\beta(t)\,dt=0.                  \tag{4}
\]
In what follows choose \(\beta=\epsilon b\) with \(b\in C[0,d]\) satisfying (4) and \(\|b\|_\infty\le1\).

## 2. Exact response difference and a derivative estimate

Let \(\mathcal D=\sinh(kr) B_1+\cosh(kr) B_2\). For real positive shifts the normalized resolvent solution on the left is
\(2-2B_2\cosh(kx)/\mathcal D\), by value and flux matching with the right solution. Consequently
\[
 H_\epsilon(s)=4r-\frac{4\sinh(kr)B_2}{k\mathcal D},
 \quad H_\epsilon(s)-H_0(s)
    =\epsilon\,\frac{\sinh k}{\mathcal D}\,J_s b,\qquad
 J_s b=\int_0^d g_s(t)b(t)\,dt,
 \quad g_s(t)=\frac4k\frac{\sinh^2(kr)}{\sinh^2 k}\sinh(2kt).           \tag{5}
\]
In the ordered expansion \(\mathcal D\) has free term \(\sinh k\) and perturbed terms containing \(\sinh(k(1-2\tau))\). In \(|\arg k|\le\pi/3\), the latter have modulus at most \(C|\sinh k|\), by Taylor expansion near zero, compactness on intermediate radii and \(\Re k\ge |k|/2\) at infinity. Thus uniformly for complex \(|\epsilon|\le R\) for a sufficiently small fixed R,
\[
       |\mathcal D/\sinh k-1|\le C\|q\|_\infty\le1/2.
\]
Also \(g_s\) is bounded on the real t interval in this sector. At large k its bound is \(C/|k|\). At zero it has a removable singularity. For b satisfying (4), \(J_0 b=J_\infty b=0\).

The continuum heat response \(P_\epsilon\) extends as a bounded analytic function to this disk in \(\epsilon\), uniformly over b. Indeed invert \(H_\epsilon(s)/s\) on the radius-one arc and rays at angles \(\pm 2\pi/3\), where \(\int |e^{sT}ds/s|<\infty\). The spectral formula proves the inversion for real \(\epsilon\), and (5) provides the bounded analytic extension. In particular
\[
     Q b=\left.\partial_\epsilon P_\epsilon\right|_0
       =\int_0^d g(t)b(t)\,dt,\qquad
     g(t)=\mathcal L^{-1}[g_s(t)/s](T).                              \tag{6}
\]

For fixed \(\delta\), consider on each mesh the queried sites on the exact background record, padding with repeated sites or an unused site if needed. Along a subsequence of refining meshes the n sites converge in \([0,\infty]\) to \(s_1,\ldots,s_n\). For any fixed real field just constructed, both its record and its target converge, with uniform convergence of records on the compactified axis by [the continuum-to-mesh argument](two_layer.md). Thus if \(\max_j|J_{s_j}b|\le\delta\), then for every real \(|\epsilon|\le R/2\), taking \(R\le1/2\), (5) makes all limiting response differences at most \(\delta/2\). On sufficiently fine meshes the background answers are legal for the perturbed field at all queried sites. They extend to a fixed record, with unqueried values set to truth. The same answers induce the same deterministic queries. The common output law gives
\[
                       |P_\epsilon-P_0|\le 2\delta W
                       \quad (|\epsilon|\le R/2)
\]
after passing to the limit. Each fixed \(\epsilon,b\) can use its own convergence threshold on that same subsequence.

Truncate the Taylor series of \(P_\epsilon-P_0\) at degree \(O(L)\), large enough to give uniform error at most \(\delta\) on \([-R/2,R/2]\). Its derivative at zero is exactly (6). The polynomial Markov inequality on this interval costs \(O(L^2)\), so by homogeneity for every real b satisfying (4),
\[
        |Qb|\le C L^2 W\left(\delta\|b\|_\infty+
                                      \max_j|J_{s_j}b|\right).          \tag{7}
\]
The analytic estimate in \(\epsilon\) and exact numerator in (5) are why the residual scale here is \(\delta\), rather than \(\sqrt\delta\).

## 3. Exponential approximation forced by a finite design

Put \(M=CL^2W\). Extend the linear functional in (7) from its graph inside \(C[0,d]\oplus\mathbb R^n\) with the displayed sum norm by Hahn–Banach. The dual bound gives weights \(w_j\) with \(\sum_j|w_j|\le M\) and a measure of variation at most \(M\delta\) on the continuous-function component. The annihilator of (4) consists of multiples of \(t\,dt\). Thus for some real c,
\[
 J(t)=ct+\sum_{0<s_j<\infty} w_j g_{s_j}(t),\qquad
             \|g-J\|_{L^1[-d,d]}\le 2M\delta                           \tag{8}
\]
by odd reflection. Endpoint terms vanish on the constraint. The kernels have a common bound on the real segment, so \(|c|\le C M\). Moreover
\[
                           |J''(iv)|\le CM\qquad(v\in\mathbb R)         \tag{9}
\]
since \(\sup_{k>0} k\sinh^2(kr)/\sinh^2 k<\infty\).

The heat kernel g is entire of growth \(|g(z)|\le C e^{C|z|^2}\). In fact, writing \(A_0=aT\),
\[
 g''(z)=\frac8{\sqrt{\pi aT}}\sum_{j\ge0}(j+1)
   \sum_{(b_*,c_*)\in\{(j+d,1),(j+1,-2),(j+2-d,1)\}}
   c_*\left(e^{-(b_*-z)^2/A_0}-e^{-(b_*+z)^2/A_0}\right).             \tag{10}
\]
This follows by differentiating (5) twice in the interior and expanding
\(\sinh^2(kr)/\sinh^2 k=e^{-2dk}(1-e^{-2rk})^2/(1-e^{-2k})^2\). The geometric expansion is absolutely integrable termwise on the inversion contour there. The transform of \(e^{-2b k}/\sqrt{s}\) inverts to \(e^{-b^2/(aT)}/\sqrt{\pi T}\) for \(b>0\). Gaussian summability on compact sets yields entire continuation and the growth bound by integrating twice. In particular \(e^{-v^2/A_0}g''(iv)\) is a nonzero periodic sine series times a nonzero constant. All \(b_*\) are multiples of \(1/4\) and the smallest frequency occurs just once. Choose a fixed \(B\) with \(B^2/A_0>C_0+1\). At some \(v=B\ell+O(1)\) we therefore have
\[
                    |g''(iv)|\ge c_1 e^{v^2/A_0}>CM+1                 \tag{11}
\]
for all sufficiently large L, with C as in (9).

## 4. Extrapolating real exponentials without paying for their frequencies

For any interval \([-d,d]\) with d fixed, any sum F of m exponentials with distinct real rates satisfies
\[
 |F(z)|\le \big[C_d(1+|z|)\big]^m\,\|F\|_{L^1[-d,d]}
                         \qquad (|\Re z|\le d/3).                     \tag{12}
\]
A polynomial of degree D in the sum can be counted as \(D+1\) real rates by the uniform limit on compact sets of powers of \((e^{\eta z}-1)/\eta\) as \(\eta\to0\).

Here is a proof. For strictly increasing rates \(\lambda_i\) and distinct ordered real points \(x_1,\ldots,x_{m-1}\), expand the evaluation determinant in which the last point is z. Factor \(e^{\lambda_i z}\) from row i and subtract the preceding row from each row in descending order. Integrating each difference gives
\[
 \frac{\det[e^{\lambda_i x_j}]_{i,j=1}^m}{\prod_{j<m}(z-x_j)}
 =\int_{\lambda_1}^{\lambda_2}\cdots\int_{\lambda_{m-1}}^{\lambda_m}
   e^{z(\sum_i\lambda_i-\sum_i t_i)}
   \det[e^{t_i x_j}]_{i,j=1}^{m-1}\,dt_1\cdots dt_{m-1},
                 \qquad x_m=z.                                      \tag{13}
\]
The identity extends across the real zeros. Induction gives a strictly positive determinant for ordered real sites, starting with \(m=1\). Thus the quotient in (13) is an integral of real exponentials with positive weights. Its modulus at z is bounded by its value at \(\Re z\), and its real restriction is convex.

Assume \(\|F\|_1>0\). In the compact set \(E=\{x\in[-d,d]: |F(x)|\le 8\|F\|_1/d\}\) choose m points maximizing the absolute evaluation determinant. Its maximum is positive, since the discarded set has length at most \(d/8\). The cardinal functions \(l_j\) obtained by replacing one site by z satisfy \(|l_j(x)|\le1\) on E. Put \(p_j(z)=\prod_{k\ne j}(z-x_k)\). Up to a real nonzero constant, \(l_j/p_j\) is the quotient (13). On each of \(E\cap[d/2,d]\) and \(E\cap[-d,-d/2]\) there is a point with \(|p_j(x)|\ge e^{-C_d m}\). Indeed both sets have length at least \(3d/8\), and the integral of the negative part of \(\log |x-x_k|\) anywhere on the real line is at most two. Average the sum of the logarithms separately on the two sets. Convexity between the two resulting points gives
\[
              |l_j(z)/p_j(z)|\le e^{C_d m}\qquad (|\Re z|\le d/3).
\]
Now \(|p_j(z)|\le (|z|+d)^{m-1}\). Interpolate F and absorb the m terms and fixed factors into (12). Vanishing \(L^1\) norm gives the zero function. This proves (12) without a separation or size condition on the rates.

## 5. Concluding the count

On a disk of radius \(B\ell+O(1)\) containing the real data interval and a fixed small circle about the point \(iv\) in (11), approximate g by its Taylor polynomial p of degree
\(D=\lceil 8L/\ell\rceil\). Its error is at most \(e^{-2L}\) for large L. Indeed on the larger radius \(\sqrt{L/\ell}\) the bound is \(C e^{C L/\ell}\), and the logarithm of the ratio of the larger to the smaller radius is \(\ell/2-O(\log\ell)\). Apply (12) to \(p-J\), which has at most \(2n+D+1\) real exponential modes counting the polynomial. By (8) its real \(L^1\) norm is at most \(C M\delta\). On the small circle of radius \(d/4\) about \(iv\), (12) and the Taylor error give
\[
        |g-J|\le e^{-2L}+CM\delta\,(C'\ell)^{2n+D+1}.
\]
The derivative discrepancy of order two at the center is greater than one by (9) and (11), so Cauchy's inequality forces
\[
          L\le (2n+D+1)(\log\ell+O(1))+O(\ell^2).
\]
Since \(D=O(L/\ell)\), this gives (2). The conclusion concerns information under bounded scalar error. It neither charges a full-vector sample as a scalar nor bounds the cost of evaluating a feasible-range estimator.

**Extension.** [Randomized adaptive queries with a fixed record](path_shift_random.md) also require (2). The extension uses a symmetric subfamily with an exactly constant denominator.
