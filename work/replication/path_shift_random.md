# Sharp shift count even for randomized adaptive sites

In the [same fixed interval experiment](../../outputs/Renewal/fixed-path.md), \(0<a_-<a_+\), let \(L=\log(1/\delta)\) and \(\ell=\log L\). For any fixed \(C_0>0\), worst expected absolute error at most
\[
        \delta\exp(C_0\ell^2)
\]
requires worst expected query count at least
\[
                 \frac{L}{2(\log\ell+O(1))}.                            \tag{1}
\]
Both suprema include all meshes. The algorithm knows the mesh and may randomize, adapt and stop early. Its decision rules are measurable. The field and the entire admissible scalar record are fixed before the algorithm draws its seed. A fixed query cap and any fixed positive uniform probability of hitting the displayed tolerance also require (1). The [upper design](log_gap_upper.md) therefore has the optimal leading count constant at the sharp leading error coefficient.

This proof uses only the coordinate construction, formula (5) and the exponential extrapolation lemma (12) of [the deterministic proof](path_shift_count.md). Neither differentiation in the perturbation amplitude nor a linearization remainder is needed. Symmetry makes the denominator exactly constant across an infinite-dimensional family.

## 1. A family with linear scalar observations and linear heat response

Take the notation \(a,r=1/4,d=3/4,k=\sqrt{s/a},q,\beta,\mathcal D\) of the deterministic proof. Its ordered integrals give
\[
         \mathcal D=\sinh k+\int_0^d\beta(t)\sinh(k(1-2t))\,dt .
\]
Fix \(b=1/8\). Choose any continuous even f on \([-b,b]\), vanishing at the endpoints, with small sup norm and zero integral. Set \(\beta(t)=f(2t-1)\) on \(|2t-1|\le b\) and zero elsewhere. The support and its reflection lie in \([0,d]\), so \(\int t\beta(t)dt=0\) and \(\mathcal D=\sinh k\) exactly. Hence the resulting real field has the prescribed length, the original fixed source and sensor and the same left conductivity a. Its scalar reading and heat value are exactly
\[
 H_f(s)=H_0(s)+\int_{-b}^b G_s(y)f(y)\,dy,\qquad
 P_f=P_0+\int_{-b}^b G(y)f(y)\,dy,
\quad
 G_s(y)=\frac2k\frac{\sinh^2(kr)}{\sinh k}\cosh(ky),\quad
 G(y)=\mathcal L^{-1}[G_s(y)/s](T).                                    \tag{2}
\]
The factor \(1/2\) from \(dt=dy/2\) is included. The odd part in y has integrated to zero. Heat inversion of the difference follows from (2) on real shifts by analytic continuation to the sector contour of the deterministic proof. The kernel decays exponentially at infinity on this contour for real \(|y|\le b\).

Uniformly in positive s, \(G_s\) is bounded on the disk \(|z|\le2b\), and \(\sup_{v\in\mathbb R}|G_s''(iv)|\le C\), by \(1-2r>2b\). The heat kernel is entire with \(|G(z)|\le Ce^{C|z|^2}\). Indeed, with \(A_0=aT\),
\[
 G''(z)=\frac1{2\sqrt{\pi aT}}\sum_{j\ge0}\ 
 \sum_{(h,c)\in\{(2j+1/2,1),(2j+1,-2),(2j+3/2,1)\}}c
 \left(e^{-(h-z)^2/(4A_0)}+e^{-(h+z)^2/(4A_0)}\right).                 \tag{3}
\]
Expand \(\sinh^2(kr)/\sinh k=e^{-k(1-2r)}(1-e^{-2rk})^2/[2(1-e^{-2k})]\) and invert after two y derivatives. The expansion interchanges with the contour integral in the physical interior by absolute convergence. Local uniform Gaussian bounds then justify continuation. Thus \(e^{-v^2/(4A_0)}G''(iv)\) is a nonzero periodic cosine series, with distinct positive frequencies and nonzero first coefficient.

## 2. A uniform finite-dimensional variance bound

Put \(w(y)=1-y^2/b^2\), \(D=\lceil 8L\rceil\). In \(L^2(w\,dy)\) take an orthonormal basis \(\phi_i\), \(1\le i\le J=\lfloor D/2\rfloor\), for the even polynomials of degree at most D orthogonal to constants. Let \(R(s)_i=\langle G_s,\phi_i\rangle_w\) and \(v_i=\langle G,\phi_i\rangle_w\). Given n arbitrary positive sites let R be the matrix with rows \(R(s_j)\). For some fixed sufficiently large \(C_1\), define
\[
             n_0=\left\lfloor\frac{L}{2(\log\ell+C_1)}\right\rfloor,
        \qquad W_*=\exp((C_0+1)\ell^2).
\]
Uniformly for \(n\le n_0\),
\[
   \sqrt{v^\top(I+\delta^{-2}R^\top R)^{-1}v}
   =\min_{\alpha\in\mathbb R^n}
     \left(\|v-R^\top\alpha\|_2^2+\delta^2\|\alpha\|_2^2\right)^{1/2}
   >\delta W_* .                                                        \tag{4}
\]
The identity follows by minimizing the quadratic. Otherwise a minimizer would have \(\|\alpha\|_1\le\sqrt n W_*\) and residual norm at most \(\delta W_*\). Write \(U(z)=c+\sum_j\alpha_j G_{s_j}(z)\), choosing c to give \(G-U\) zero weighted mean. Both G and all \(G_s\) admit Taylor truncations through degree D with uniform error \(O(2^{-D})\) on \([-b,b]\) by the larger disk bound. Thus the component of \(G-U\) orthogonal to all even polynomials through degree D has weighted norm at most \(C(1+\sqrt n W_*)2^{-D}\). The other component is bounded by the residual, giving
\[
  \|G-U\|_{L^1[-b/2,b/2]}\le C\delta W_*,\qquad
                 \sup_{t\in\mathbb R}|U''(it)|\le C\sqrt n W_* .         \tag{5}
\]

Take \(B^2/(4A_0)>C_0+2\). By (3) there is a point \(it\), \(t=B\ell+O(1)\), where \(|G''(it)-U''(it)|>1\). Approximate G by its Taylor polynomial p of degree \(m=\lceil8L/\ell\rceil\) on a disk of radius \(B\ell+O(1)\) containing the circle of radius \(b/8\) about this point. The error is at most \(e^{-2L}\) by Cauchy on the larger radius \(\sqrt{L/\ell}\). The sum \(p-U\) has at most \(2n+m+1\) real exponential modes counting the polynomial. Apply [inequality (12)](path_shift_count.md) on the interval \([-b/2,b/2]\) and then Cauchy's inequality on the small circle. By (5),
\[
      1\le C\left[e^{-2L}+\delta W_* (C'\ell)^{2n+m+1}\right].
\]
This is impossible for \(n\le n_0\) if \(C_1>\log C'+1\) is fixed sufficiently large. Indeed the resulting deficit in the exponent is of order \(L/\log\ell\), much larger than \(m\log\ell+\ell^2\). This proves (4).

## 3. One mesh and one distribution of fixed records

Draw a standard Gaussian vector Z in \(\mathbb R^J\), and let \(\eta=L^{-5}\). Replace Z by zero if \(\|Z\|_\infty>L\), denoting the result by \(Z_*\). In (2) use
\[
                 f(y)=\eta\,w(y)\sum_i (Z_*)_i\phi_i(y).
\]
It meets all conditions of section 1. To see the sup norm bound, any polynomial p of degree at most D satisfies \(\|p\|_\infty\le C D^2\|p\|_{L^2(w)}\). By Markov's inequality its modulus stays at least half its maximum on an interval of length at least \(cD^{-2}\), and the w integral on that interval is at least \(c'D^{-4}\). Thus \(\|f\|_\infty\le C\eta D^2 L\sqrt J=o(1)\).

At fixed \(\delta\) the closed cube of retained coefficients gives a compact set of continuous physical conductivities in sup norm. This follows from continuity of the inverse in section 1 of the deterministic proof and uniform invertibility of the coordinate map with positive derivative magnitude bounded below. Choose **one** sufficiently fine mesh on which every field in that family, sampled on the faces, has scalar record within \(\delta/8\) uniformly over all shifts of its continuum record and heat response within \(\delta/8\) of its continuum target. Such a common mesh exists by the [continuum convergence proof](two_layer.md). For clarity, along any subsequence of alleged failures one may first take a uniformly convergent subsequence of physical coefficients. The same energy compactness proof applies to these varying sampled fields since the coefficients converge uniformly to the limiting field. Monotonicity gives uniform convergence in the shift, and the continuum responses of the varying fields converge uniformly by (2) and compactness of the parameter cube. Heat convergence follows in the same way.

Round \(\log s\) to the nearest integer multiple \(k\delta\) with fixed tie rule, writing \(s_k=e^{k\delta}\). Independently draw standard normals \(\xi_k\) for every integer k and clip them to \([-1/(2\eta),1/(2\eta)]\) to obtain \(\xi_k^*\). Return the fixed record
\[
       Y(s)=H_0(s_k)+\eta R(s_k) Z_* +\eta\delta\,\xi_k^* .
\]
Rounding costs at most \(\delta/8\) by the log derivative bound \(1/4\) for a probability spectral measure. Clipping bounds the noise by \(\delta/2\). Together with the common mesh error the record is legal at every s. All random inputs are independent of the algorithm seed.

## 4. Conditional accuracy on short transcripts

Couple to the auxiliary process without clipping or replacement, targeting the continuum variable \(P_0+\eta v^\top Z\). Up to return or \(n_0\) queries the observations agree except with probability at most
\[
             2J e^{-L^2/2}+2 n_0 e^{-1/(8\eta^2)}.
\]
At each fresh bin the auxiliary noise is independent of the past. On agreement with no replacement, the true mesh target is within \(\delta/8\) of the auxiliary one. The decision rules can be extended arbitrarily to incompatible histories. Equivalently, force a dummy return if there is no parameter in the prior cube consistent with the visited bin values and clipped noise intervals. This is a finite linear feasibility test and does not alter legal runs.

Condition on the seed and the auxiliary transcript up to return or cap, including whether the algorithm returned. Each fresh bin after normalization is a linear measurement of Z with independent Gaussian noise of standard deviation \(\delta\). Repeated bins are determined. Completing the square successively adds each new row's outer product divided by \(\delta^2\) to the precision, since the choice of a fresh bin is fixed by past data and seed. Thus the conditional target is normal with standard deviation
\[
          \eta\sqrt{v^\top(I+\delta^{-2}R^\top R)^{-1}v}
               >\eta\delta W_*
\]
by (4), with R formed from distinct visited bins. No field or record was chosen after seeing the queried sites.

Let \(h=\delta\exp((C_0+1/2)\ell^2)\). A conditional Gaussian density bound and the coupling show that under the legal distribution the probability of both return by \(n_0\) and absolute error at most h is at most
\[
    C(h+\delta)/(\eta\delta W_*) +2J e^{-L^2/2}+2n_0 e^{-1/(8\eta^2)}
                    =O(e^{-c\ell^2}).
\]
Worst expected loss as in the claim bounds the probability of larger error by \(e^{-\ell^2/2}\). Hence the mean query count under this legal input law is at least \(n_0(1-O(e^{-c'\ell^2}))\), proving (1). With a fixed cap at \(n_0\), a fixed positive probability of success is already impossible by the conditional accuracy bound alone. The claim for expected counts uses expected absolute loss, since a success-probability criterion alone permits deliberate early failure.

No oracle solving cost, precision cost or explicit bound on the common mesh size is implicit in (1).
