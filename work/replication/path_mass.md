# Local diffusion, scalar observations and two noisy vector solves

## Working brief

Can locality invalidate the sharp scalar query obstruction? For normalized positive real resolvent data at one endpoint, the full-record constant and site count transfer to conservative mass-lumped paths, even with known spectrum and polynomial coefficient bounds. The site count alone survives superpolynomially small perturbations of homogeneous coefficients on an expanding interval. An interval PDE with unit density and a fixed sensor also inherits the bounds after accounting for the known constant mode, at the cost of high conductivity contrast. The decisive access test goes the other way. Two noisy full vectors give a dimension-independent error bound \(C(1+\|A\|)^5\delta\) for the endpoint heat of any positive semidefinite Jacobi matrix with nonpositive off-diagonals. A remaining question is whether fixed-domain uniformly elliptic scalar data with a fixed sensor can have the same site count.

## Model and claims

Use \(L=\log(1/\delta),\ l=\log L,\ t=L/\pi,\ S=\sqrt{\delta/L},\ c_*=2/\pi^2\). The only observations are a fixed real record within absolute error \(\delta\) of
\[
 H(s)=e_1^T s(sI+A)^{-1}e_1,\qquad s>0.
\]
The desired number is \(f=e_1^T e^{-A}e_1\). No matrix entries, products, other sources or spatial readings are supplied. All logarithms are natural. The scalar results below use the [full-record proof](bounded_inverse.md), [fixed design](sharp_schedule.md), [deterministic obstruction](sharp_count.md) and [randomized transfer](random_sharp.md). They are conditional on those arguments. The vector estimate in §6 is independent.

Let \(n=\lceil L^2 l^2\rceil,\ B=2L^2 l,\ h=2/\sqrt B\). Take a reflecting path of \(n+1\) vertices on \([0,nh]\) with normalized masses \(m_i>0,\ \sum m_i=1\), conductances \(c_i>0\), and
\[
 M=\operatorname{diag}m_i,\qquad u^T K u=\sum_{i=1}^n c_i(u_{i+1}-u_i)^2,\qquad A=M^{-1/2}K M^{-1/2}.
\]
The physical masses and conductances are \(nh\) times these normalized ones. Unit density and conductivity give the trapezoidal masses \(m_i^0=1/n\) with half-weights at the two ends and \(c_i^0=B/(4n)\). Thus \(m_i/m_i^0\) and \(c_i/c_i^0\) are the nodal density and edge conductivity. The same two endpoint scalars are obtained for \(M^{-1}K\) by diagonal similarity.

The following information can be given for free, including the **entire spectrum** and the end mass
\[
 \lambda_j=B\sin^2\!\frac{j\pi}{2n}\quad(0\le j\le n),\qquad m_1=1/(2n).
\]
For sufficiently large \(L\) both coefficient ratios can be restricted to \([n^{-7},5n]\).

* The minimax error from the full record is \((1+o(1))S\), including worst expected absolute loss under randomization.
* A fixed design of \((c_*+o(1))L\log L\) sites attains that error. Worst expected absolute loss \(O(S)\) requires worst expected count at least \((c_*-o(1))L\log L\), including randomized adaptive algorithms. A fixed cap below that coefficient by any fixed amount forces loss at least \(S\exp(c L^b)\) for some \(c,b>0\).
* The **count lower bound** holds even when both ratios lie within \(\exp(-l^2/2)\) of one. The full-record constant on this smaller family is left open. The interval length \(nh\asymp L l^{3/2}\) grows. The same count conclusion holds with known trapezoidal masses, slightly variable conductivity and nonnegative killing, as detailed in §4.

All upper bounds follow from the spectral theorem and the cited scalar upper bounds. The lower proofs below keep the dimension, spectrum and sensor common across the hard inputs. These are information bounds, without a finite-precision or runtime assertion.

## 1. Compression to a polynomial spectral interval

Let \(a=1/l,\ D=B/2=L^2l,\ \phi(s)=D(s+a)/(s+D)\). Push a zero-mass signed witness \(\sigma\) forward by \(\lambda\mapsto\phi(\lambda)\) to obtain \(\tau\). Its support lies in \([a,D]\), its mass remains zero and its variation does not increase. Subtracting \(s/(s+D)\) inside the integral gives the exact identity
\[
 H_\tau(s)=P(s)H_\sigma(\phi(s)),\qquad
 P(s)=\frac{(D-a)s}{(s+a)(s+D)}\in[0,1]\quad (s>0).
\]
For the prescribed-site obstruction simply use the transformed sites \(\phi(s_j)\). For the full-record pair the uniform data bound survives. We verify preservation of the heat lower bounds because a direct Lipschitz estimate on the spectral pushforward would lose exponentially too much.

Use the upper half of the inversion contour for \(e^s H(s)\,ds/s\), writing \(s=te^z\). For a small fixed \(d>0\) start at \(-d\), go vertically to \(-d+i(\pi/2-d)\), along \(z=i\pi/2+(1+i)x,\ |x|\le d\), then horizontally to infinity. The target equals the imaginary part of the upper integral divided by \(\pi\), by closing with its conjugate on the left and integrating the resolvent of each rate. The contour stays away from the negative axis, justifying integration against a finite signed measure. Write
\[
 \zeta(z)=\log(\phi(te^z)/t)
 =z+\log(1+a e^{-z}/t)-\log(1+te^z/D).
\]
On the bounded contour and a fixed neighborhood of its center \(m=i\pi/2\), \(t(\zeta-z)=O(1/l)\) and \(P(te^z)=1+O(1/(tl))\), also for any fixed number of derivatives of the differences. The upper contour maps into the closed upper strip. On the far ray, starting at a fixed \(x\) with \(e^x\sin d>\pi\), the compressed integral is \(O(e^{-\pi t})\) by the uniform sector bound on \(H_\tau\). The same holds for the original integral.

**Prescribed sites.** Use the signed witness of [the local obstruction](sharp_count.md) at the transformed sites. With its notation \(H_\sigma(te^z)=c(u+vz)e^{-z^2}e^{-L-it z}F(z)\), \(\log F=A_0\) locally at \(m\), \(\Re A_0(m)\ge c_1 G\), and \(A_0^{(j)}=O(G)\) for \(1\le j\le3\) in a fixed disk. Here \(L^\gamma\le G\le L^{1-\gamma}\). The transformed integral has the same base phase \(t(e^z-iz)\) with logarithmic correction
\[
 A_0(\zeta(z))-it(\zeta(z)-z).
\]
Its value at \(m\) changes by \(O(G/(tl)+1/l)\), the derivative bounds remain \(O(G)\), and the compact contour modulus estimate \(|F(\zeta)|\le \exp(CG)\) still holds. Its analytic amplitude is \(cP(te^z)(u+v\zeta)e^{-\zeta^2}\). Thus the displaced saddle argument there applies with the same \(G\), including the choice of the two real phase coefficients after the displacement. The conclusion is a zero-mass witness of bounded variation with data \(\le\delta/2\) in modulus on the prescribed sites and heat at least \(S\exp(cL^\gamma)\), reducing \(c>0\) if needed.

**Full record.** Fix the Fejér degree and band width in §3 of [the full-record proof](bounded_inverse.md) before letting \(L\) increase. Its function \(g(z)=H_\sigma(te^z)\) satisfies, on each closed substrip \(|\Im z|\le y_0<\pi\),
\[
 |g(z)|+t^{-1}|g'(z)|\le C e^{-L+t|\Im z|}.
\]
Indeed each of finitely many Fourier bands lies within a fixed distance of \(\pm jt\), \(j\ge1\), has uniformly bounded spectral density before the multiplier, and the data multiplier is \(O(e^{-\pi|\xi|})\) there. The finite-band formula continues analytically into the strip. Consequently on the bounded upper contour
\[
 |P(te^z)g(\zeta(z))-g(z)|\le (C/l)e^{-L+t\Im z}.
\]
The integral of \(e^{t\Re e^z-L+t\Im z}|dz|\) there is \(O(S)\). On the central segment \(\Re e^z+\Im z=\pi/2+x-e^x\sin x\le\pi/2-x^2/2\) for small \(d\). On both remaining bounded parts it is smaller than \(\pi/2\) by a fixed amount, by monotonicity along each part. The change in heat is therefore \(o(S)\). The original fixed-degree strict data slack and the limiting constant obtained by sending band width and degree to infinity are preserved.

## 2. A fixed spectral grid with small variation cost

Every signed measure of bounded variation on \([a,D]\) can be replaced by coefficients \(b_j\) on the displayed spectral grid, \(1\le j\le n\), with unchanged total mass, variation at most \((1+O(1/l))\) times the old variation, and errors \(o(\delta)\) for heat and every positive resolvent. In particular \(b_0=0\). This step uses signed weights.

First reduce to finitely many rates by rounding in \(\log\lambda\) to mesh \(e^{-2L}\) within the given interval. The two log derivatives are bounded by \(1/e,1/4\). For each remaining rate \(u\), set \(y=2(\lambda/u-1)\) and use grid points in \([-1,1]\) in this coordinate. On \(|y|\le 4/5\) the nearest such point is within \(C\sqrt{B/u}/n=O(1/(Ll))\), by differentiating the sine parametrization or its inverse. Here \(u\in[a,B/2]\).

Let \(k=\lceil 4L\rceil\). For any polynomial \(p\) of degree at most \(k\), put \(q(y)=p(y)(1-y^2)^{4k}\). Its maximum modulus on \([-1,1]\) occurs at \(|y|\le3/4\). Indeed the Chebyshev expansion on \([-1/2,1/2]\) gives
\(\|p\|_{[-1,1]}\le C4^k\|p\|_{[-1/2,1/2]}\). Outside \([-3/4,3/4]\), the ratio to the lower bound \((3/4)^{4k}\|p\|_{[-1/2,1/2]}\) for the maximum of \(|q|\) is at most \(C4^k(7/12)^{4k}=o(1)\). Bernstein's polynomial inequality gives \(|q'|\le C k\|q\|_\infty\) on \([-4/5,4/5]\). The closest grid point to a maximum thus yields
\[
 |p(0)|\le \|q\|_\infty\le (1+O(1/l))\max_{\rm local\ grid}|p|.
\]
Extending this evaluation functional from polynomial samples to the finite \(\ell^\infty\) space gives real weights of \(\ell^1\) norm \(\le1+O(1/l)\) exact through degree \(k\), in particular for constants. Both kernels as functions of \(y\) are bounded by one on the Bernstein ellipse of parameter two since \(\Re\lambda>0\). Their Chebyshev truncations have uniform error \(O(2^{-k})=o(\delta)\). Combining the weights proves the assertion.

## 3. Jacobi realization and the full-record pair

Given positive probabilities \(w_j\) on the grid including \(w_0=1/(2n)\), orthonormalize \(1,\lambda,\ldots,\lambda^n\) with alternating leading signs starting positive. Multiplication by \(\lambda\) in this basis gives a symmetric tridiagonal matrix \(J\) with strictly negative neighboring entries, by orthogonality and the leading coefficient ratios. Its first-coordinate spectral weights are \(w_j\). The vector \(v_i=\sqrt{w_0}\,p_{i-1}(0)\) is the normalized ground eigenvector. It is strictly positive since taking absolute values cannot increase the quadratic form, a nonnegative ground eigenvector cannot have an interior or endpoint zero by the three-term equation, and the first component is positive. Put
\[
 m_i=v_i^2,\qquad c_i=-J_{i,i+1}v_i v_{i+1}.
\]
Then \(Jv=0\) fixes the diagonal and \(J=M^{-1/2} K M^{-1/2}\). In particular the endpoint stationary mass is the weight at zero.

Here are quantitative lower bounds when all \(w_j\ge 1/(2nl)\). Write \(w^0\) for trapezoidal spectral weights \(1/n\) with half-weights at \(j=0,n\). The cosine basis \(1,\sqrt2\cos(k\theta)\ (1\le k<n),\cos(n\theta)\), where \(\lambda=B(1-\cos\theta)/2\), is orthonormal for \(w^0\), directly by summing finite cosines. It gives the homogeneous path stated above by the cosine recurrence. Each polynomial \(p=p_k\) has norm at most \(\sqrt{2l}\) for \(w^0\). Differentiating this expansion at zero and using Cauchy–Schwarz gives
\[
 |p'(0)|\le C n^{5/2}\sqrt l/B.
\]
Orthogonality to \((p(\lambda)-p(0))/\lambda\) for \(k\ge1\) gives
\[
 \frac{1-w_0p(0)^2}{B}
 \le \sum_{j>0}\frac{w_j p(\lambda_j)^2}{\lambda_j}
 \le |p(0)|\big(\lambda_1^{-1}+w_0|p'(0)|\big).
\]
Since \(\lambda_1\ge B/n^2\), this implies \(|p(0)|\ge c n^{-2}\) by separating the case \(w_0p(0)^2\ge1/2\). The constant polynomial has value one. Hence \(m_i\ge c n^{-5}\). Testing the spectral gap on the indicator of the vertices left of an edge gives \(c_i\ge\lambda_1 M_{\rm left}(1-M_{\rm left})\ge c B n^{-7}\), with \(M_{\rm left}\) their normalized mass. Also \(c_i\le B\) by the operator norm. These estimates imply the claimed coefficient bounds for large \(n\).

For the full-record pair take \(b\) from §§1–2 with \(\sum b_j=0,\ \|b\|_1\le1+O(1/l)\). Multiply it by \((1-w_0-1/l)/\max(1,\|b\|_1)\). For the resulting \(b'\), use \(2(b')^+\) and \(2(b')^-\), adding the same \(w_0\) at zero, \(1/(nl)\) at each positive node and any leftover at a common positive node. These probabilities satisfy the weight requirements. The midpoint record is feasible by the fixed-degree slack. The heat half-gap loses only a \(1+o(1)\) factor, giving the claimed constant after the limits in §1.

## 4. Near-homogeneous randomized obstruction

In §§1–2 the prescribed-site direction \(b\) satisfies \(\|b\|_1\le C,\ b_0=0,\ \sum b_j=0\), with \(|H_b|\le\delta\) on those sites and \(f_b\ge S\exp(c L^\gamma)\). This premise holds for every fixed deficit from \(c_*\) and all sufficiently large \(L\), with constants depending on the deficit. Use the [randomized transfer](random_sharp.md) on the \(n\) positive nodes. For clarity the following are the changes.

Keep \(w_0=w_0^0\). On the positive nodes use the prior \(w^0+\epsilon P_0 Z\), where \(P_0=I-\mathbf 1\mathbf 1^T/n\), \(Z\) is standard Gaussian in \(\mathbb R^n\), and \(\epsilon=e^{-l^2}/(2nL)\). Round queries in log shifts at mesh \(\delta\) and add independent \(N(0,\epsilon^2\delta^2)\) noise once per bin. In the legal experiment revert to \(w^0\) if any component of \(P_0Z\) exceeds \(L\) in absolute value, and clip bin noise to \(\pm\delta/2\). Thus \(|w_j/w_j^0-1|\le e^{-l^2}\), and the record differs from the ideal path data by at most \(5\delta/8\). Through a cap of \(q=O(L\log L)\) the two experiments disagree with probability \(O(e^{-c' L^2})\) by a union bound on coordinates and fresh bins.

In the auxiliary experiment, conditional on the seed and transcript, the target is Gaussian. Its standard deviation is at least
\[
 \epsilon\, \frac{|f_b|}
 {(\|b\|_2^2+\delta^{-2}\sum_{\rm fresh}|H_b(s_{\rm bin})|^2)^{1/2}}
 \ \ge\ S\exp(c'' L^\gamma)
\]
whenever the cap has a fixed deficit from \(c_*L\log L\). This is the posterior precision argument in [the randomized proof](random_sharp.md), applied at the rounded sites. It uses \(P_0 b=b\) on the positive nodes. The factors \(e^{-l^2}\) and inverse polynomials are absorbed by reducing the positive constant in the exponent. A clipped output has expected absolute loss on the event of return by the cap at least this lower bound times \(\sqrt{2/\pi}\) times the probability of return, up to an \(O(e^{-c''' L^2})\) coupling cost by bounded second moments. Thus the return probability is \(o(1)\) at loss \(O(S)\), giving the same worst expected count coefficient. This argument also yields the fixed-cap success-probability obstruction by the maximum of the posterior Gaussian density.

It remains to check the local coefficients. Put \(d_L=e^{-l^2}\). For two spectral norms within the squared factors \(1\pm d_L\), the monic orthogonal polynomial norms are within factors \(\sqrt{1\pm d_L}\) by their minimum-norm property. Off-diagonal magnitudes, as ratios of successive monic norms, therefore change by a relative \(O(d_L)\). For an orthonormal polynomial \(p_k\) in the perturbed norm, its projection in the original norm onto degrees below \(k\) has norm \(O(d_L)\). Indeed its inner product against any original unit polynomial of lower degree equals the change of inner product up to sign and is bounded by \(d_L\|p_k\|_{w^0}\). The remaining coefficient on the original polynomial of the same degree is \(1+O(d_L)\) by normalization and sign. Thus \(\|p_k-p_k^0\|_{w^0}=O(d_L)\), and evaluation at zero costs at most \(1/\sqrt{w_0^0}=\sqrt{2n}\). Since \(p_k^0(0)\) is one or \(\sqrt2\), both mass and conductance ratios differ from one by \(O(\sqrt n\,d_L)\), as required. If smooth fields are desired for the **discrete** model, disjoint bumps of width comparable to \(h\) can interpolate the density at nodes and the conductivity at edge midpoints. For cell-averaged edge coefficients use bumps supported inside each edge with normalized mean one. Every fixed derivative order \(k\) costs at most \(C_k h^{-k}\), still giving convergence to the constant fields.

There is also a version with **known masses**. Use \(v_i^0=\sqrt{m_i^0}\), conductances \(-J_{i,i+1}v_i^0 v_{i+1}^0\) and diagonal killing
\[
 V_i=L^{-1}+(Jv^0)_i/v_i^0.
\]
Since \(Jv=0\) and \(v_i/v_i^0=1+O(\sqrt n d_L)\), the second term is \(O(B\sqrt n d_L)=o(1/L)\) uniformly by tridiagonality and the bounded neighboring ratios of \(v^0\). This realizes \(J+L^{-1}I\) with nonnegative killing. Any procedure for that shift can be simulated from unshifted queries at \(s+L^{-1}\) by multiplying answers by \(s/(s+L^{-1})\). The target changes by \(e^{-1/L}\). The positive shift can also be applied to the larger polynomial-contrast family if strict positivity is required, there keeping its original masses and using spatially constant killing.

## 5. A continuous, high-contrast transfer

Consider the Neumann form on a line segment with unit density. Alternate \(n+1\) rooms of lengths \(m_i\) and \(n\) links of common length \(\eta\). On each room use conductivity \(K_* m_i\), on each link use conductivity \(\eta c_i\). Let \(g=m_1^{-1/2}\mathbf1_{\rm first\ room}\). Use the scalar resolvent and heat with \(g\) at both ends of the inner product. The length \(T=1+n\eta\) is common. Rescale to \([0,1]\) by dividing all lengths by \(T\), conductivities by \(T^2\) and normalizing the indicator again, a unitary change of variables.

In each piece use the local coordinate in \([0,1]\). The squared norm sums the integrals of \(u^2\) weighted by lengths. The energy \(\mathcal E\) sums integrals of \(|u'|^2\) weighted by \(K_*\) and \(c_i\), respectively. We claim uniformly for \(s>0\)
\[
 H_{\rm path}(s)-2\eta/\min m_i
 \ \le H_{\rm PDE}(s)\le
 H_{\rm path}\big((1+4\max c_i/K_*)s\big).
\]
Use the variational formula \(\sup_u [2\langle g,u\rangle-\|u\|^2-\mathcal E(u)/s]\). For the lower estimate interpolate the path optimizer by constants on rooms and straight lines on links. The optimizer has weighted norm at most one and the added link norm squared is at most \(2\eta\sum z_i^2\le 2\eta/\min m_i\) for its room values \(z_i\).

For the upper estimate take room means \(z_i\). Jensen bounds the mass below by the room contribution of these means and the linear term agrees exactly. Each room endpoint differs from its mean by at most the local \(L^2\) norm of the derivative. Splitting each mean difference into the link jump and the two room offsets, then using the triangle inequality in weighted edge norm, gives
\[
 (z^T K z)^{1/2}
 \le \mathcal E_{\rm links}^{1/2}
   +2\sqrt{\max c_i/K_*}\,\mathcal E_{\rm rooms}^{1/2}.
\]
Cauchy–Schwarz gives the claim.

For example choose \(\eta=\delta^4 n^{-7}\), \(K_*=B\delta^{-4}\). The uniform log derivative of the normalized resolvent is at most \(1/4\), so the discrepancy is \(O(\delta^4)\) by §3. The [full-record scalar modulus](bounded_inverse.md), applied to this pair of probability spectral measures, bounds their heat discrepancy by \(O(\delta^2/\sqrt L)=o(\delta)\). The common record of §3 remains legal by the strict fixed-degree slack. The legal distribution of §4 also has slack, and its target changes by \(o(\delta)\) uniformly. This proves the two scalar lower bounds for these actual divergence-form PDEs, with the same upper bounds by the spectral theorem.

**A fixed sensor.** Fix any \(0<\theta<1\) and prescribe \(g=\mathbf1_{[0,\theta]}/\sqrt\theta\) on the unit interval, independently of the noise. The sharp full-record radius is now \((1+o(1))\sqrt{1-\theta}\,S\) and the sharp count coefficient stays \(c_*\). Indeed the stationary mass is exactly \(\theta\), so subtract this known contribution and apply the scalar upper bounds to the remaining mass \(1-\theta\). For the lower bounds use the preceding construction with internal noise \(\delta'=\delta/(1-\theta)\) and its corresponding \(L,n,B\). Write \(w_0^{\rm old}=1/(2n)\) and replace each old grid probability by
\[
 w_0^{\rm new}=\theta T,\qquad
 w_j^{\rm new}=\frac{1-\theta T}{1-w_0^{\rm old}}\,w_j^{\rm old}\quad (j>0).
\]
For small enough noise \(T=1+n\eta\) gives \(\theta T<1\). Both path observables change by this same known affine transformation. The first room now has length exactly \(\theta\) after rescaling. All positive weights are still at least \(c_\theta/(nl)\). Repeating the derivative argument of §3 with \(w_0^{\rm new}\) of order one gives \(|p_k(0)|\ge c_\theta n^{-5/2}/\sqrt l\), hence \(\min m_i\ge c_\theta n^{-5}/l\). The uniform discrepancy of the PDE approximation remains \(O_\theta((\delta')^4)\). The transformed record costs at most \((1+o(1))\delta\) before applying the fixed slack from §3 or §4, so is legal for all sufficiently small noise. Heat gaps and the loss lower bound scale by \(1-\theta+o(1)\), giving the stated constant and count. Alternatively the single fixed centered sensor
\[
 g_*=\frac{\mathbf1_{[0,\theta]}-\theta}{\sqrt{\theta(1-\theta)}}
\]
has the original full constant one and count \(c_*\). For either operator function under consideration, the observable for \(g\) is \(\theta\) plus \(1-\theta\) times the observable for \(g_*\), exactly.

The conductivity is positive and piecewise constant for each problem. Its contrast grows and internal interfaces can be arbitrarily fine. The argument gives no uniform ellipticity theorem as \(\delta\downarrow0\).

## 6. A different answer for two noisy vector readings

Let \(J\) be **any** symmetric positive semidefinite tridiagonal matrix with off-diagonals \(-b_i\le0\) and norm at most \(R\). If full vectors \(s(sI+J)^{-1}e_1\) at \(s=1,2\) are known to componentwise absolute error \(\delta\), the endpoint heat is determined to absolute error
\[
 C(1+R)^5\delta
\]
with an absolute constant independent of dimension, masses and lower edge bounds. This is an information bound. One estimator takes the midpoint of the feasible range over the stated matrix class.

Write \(x=(I+J)^{-1}e_1,\ y=(2I+J)^{-1}e_1\). For a second consistent matrix \(\widetilde J\) use tildes. Each corresponding pair of components differs by at most \(2\delta\). The Neumann series in \(RI-J\), entrywise nonnegative and of norm at most \(R\), gives \(0\le y_i\le x_i\le q^{i-1}\), \(q=R/(R+1)\). Indeed to reach \(i\) requires at least \(i-1\) powers. The same estimates hold for tildes.

For an edge \(i\), put
\[
 W_i=x_{i+1} y_i-x_i y_{i+1},\qquad T_i=\sum_{j>i} x_j y_j .
\]
If \(G_i(s)\) is the first diagonal entry of the inverse of \(sI+J\) **restricted before inversion** to vertices \(i+1,\ldots\), then \(x_{i+1}=b_i x_i G_i(1)\), \(y_{i+1}=b_i y_i G_i(2)\). The resolvent identity on this tail and its spectrum in \([0,R]\) give
\[
 T_i=b_i W_i,\qquad
 W_i=b_i x_i y_i(G_i(1)-G_i(2))
 \ge x_i y_{i+1}/(1+R)\ge y_i y_{i+1}/(1+R).
\]
These statements include disconnected edges. The geometric bound gives
\[
 \sum_i |T_i-\widetilde T_i|\le C\delta\sum_{j\ge1}j q^{j-1}
 \le C\delta(1+R)^2,\qquad
 \sum_i |W_i-\widetilde W_i|\le C\delta(1+R).
\]
Using \(0\le\widetilde b_i\le R\), we obtain
\[
 \sum_i |b_i-\widetilde b_i|y_i y_{i+1}
 \le (1+R)\sum_i\big(|T_i-\widetilde T_i|+R|W_i-\widetilde W_i|\big)
 \le C\delta(1+R)^3.
\]
For \(D_0=J-\widetilde J\), the identity \(D_0 y=(2I+\widetilde J)(\widetilde y-y)\) bounds \(\|D_0 y\|_\infty\le C(1+R)\delta\) by tridiagonality. Isolating the diagonal term of each row and multiplying by \(y_i\) controls \(\sum_i |(D_0)_{ii}|y_i^2\) by this last norm times \(\sum_i y_i\) plus twice the preceding edge estimate. Replacing the second factor \(y_j\) by \(\widetilde y_j\) costs at most \(C R\delta\sum_i y_i\), since each absolute row sum is at most \(6R\). In all,
\[
 \sum_{i,j}|(D_0)_{ij}|y_i\widetilde y_j\le C\delta(1+R)^3.
\]

The semigroup \(U(u)=e^{-uJ}\) is entrywise nonnegative by expanding in \(RI-J\), and \(U_{ii}(v)\ge e^{-Rv}\). For \(0\le u\le1\), integrate only times \(u+v\) in the Laplace representation of \(y_i\). Positivity and the semigroup property give
\[
 y_i\ge \int_0^\infty e^{-2(u+v)}e^{-Rv} U_{i1}(u)\,dv
 \ge e^{-2}U_{i1}(u)/(2+R).
\]
The analogous bound holds for \(\widetilde J\). Duhamel's identity now bounds the absolute difference of endpoint heats by \(e^4(2+R)^2\sum_{i,j}|(D_0)_{ij}|y_i\widetilde y_j\), proving the result.

For the polynomial spectral range of the hard paths this is \(o(S)\). The two vector readings supply spatial information absent from the scalar experiment. The estimate concerns noise in the displayed symmetric coordinates, and does not establish a two-vector bound for the unbounded continuum operators of §5.
