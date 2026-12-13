# Heat prediction with unknown conductivity and unknown reaction

Consider the [fixed sensor experiment](path-results.md). Keep the same scalar target and allow an unknown cell reaction \(0\le q\le20\), in addition to unknown face conductivities \(0.3\le a\le3\). Two specific [complete readings can coincide](../../work/replication/killing_path.md) even when q is known. The result below gives a way to decide from the observations when enough shifts have been queried.

**Theorem.** For these coefficient bounds there is a deterministic algorithm with a uniformly bounded number of real shifted field observations and scalar heat error at most \(C_T\delta\), on every equal-cell mesh divisible by four. Each returned normalized field can have arbitrary Euclidean error at most \(\delta\). The constants can depend on the physical experiment. No advance numerical value of either constant is needed to run the stopping rule. The fit is a convex quadratic problem with box constraints. The guarantee concerns information and exact postprocessing. Neither a small bound on the number of observations nor low floating-point cost follows.

## Data and stopping rule

Write \(h=1/N,\ (Dv)_i=v_i-v_{i+1},\ A=h^{-2}D^\top a D+q\), using vectors as diagonal matrices where appropriate. Put \(U=2\mathbf 1_{j\le N/4}\), \(u=U/\sqrt N\) and \(\|w\|_h^2=h\sum |w_j|^2\). The target is \(P=h U^\top e^{-TA}U\). At each \(s\ge1\) rescale the observation of \(s(s+A)^{-1}u\) by \(\sqrt N/s\) to get \(v_s=(s+A)^{-1}U\) with error at most \(\delta\) in this norm. The same holds for a normalized right-hand-side residual at most \(\delta\), by positivity of A.

Read \(g=v_1\), then \(v_{s_j}\) at \(s_j=1+1/j,\ j=1,2,\ldots\). Clip the readings into \([0,2]\) and additionally bound the observed g below by \(m=e^{-2\sqrt{70}}/42\). Hats denote these clipped observations. None of these operations increases the error. The maximum principle gives the upper and zero bounds. For the positive lower bound, \(h\sum(1+q_i)g_i=1/2\), so \(\max g\ge1/42\). Starting at a minimum, march in either outward direction, with increasing coordinate in that direction. Write \(p_i=a_i(g_{i+1}-g_i)/h\). Then \(p_{i-1}\le0\) at the starting cell and
\[
 p_i^+\le p_{i-1}^++21h g_i,\qquad
 g_{i+1}\le g_i+h p_i^+/0.3 .
\]
The sum of \(g_i\) and \(p_{i-1}^+/\sqrt{21\cdot0.3}\) increases by a factor at most \((1+h\sqrt{70})^2\) per step. This proves the stated m.

For each shift after the anchor compute
\[
 e^s=U(g-v_s)-(s-1)gv_s,\qquad
 W_i^s=h\sum_{l\le i}(e_l^s-\bar e^s),\qquad
 \bar e^s=h\sum_l e_l^s.
\]
Use the same formulas on the clipped data. For exact data \(\bar e^s=0\), and subtraction of the two equations gives
\[
 W_i^s=\frac{a_i}{h}(g_{i+1}v_{s,i}-g_i v_{s,i+1}),\qquad
 D(v_s/g)_i=hR_i W_i^s,\qquad R_i=(a_i g_i g_{i+1})^{-1}.
 \tag{1}
\]
This is the discrete Wronskian, computed by summation. Subtracting the mean makes both endpoint fluxes vanish even for perturbed data. Write \(d_i=\min(ih,1-ih)\). The clipped formula for e has partial derivatives bounded by 4 in each field. Removing its mean contracts the error in \(\|\cdot\|_h\). Summing from the nearer endpoint gives
\[
 |\widehat W_i^s-W_i^s|\le 8\delta\sqrt{d_i}.
 \tag{2}
\]
After k additional fields stop as soon as, on every interior face,
\[
 \max_{j\le k}|\widehat W_i^{s_j}|+8\delta\sqrt{d_i}\ \ge\ 2^{-k}d_i.
 \tag{3}
\]
The noise allowance in (3) is intentional. The proof charges the parts that may be hidden by this allowance.

## Why a bounded number of fields suffices

We use the [visibility proof](../../work/replication/hidden_flux.md). For the stated numerical ranges and fixed source, no interior cut has zero flux for **all** positive shifts. A hypothetical cut in the source would equate two Neumann traces. Counting the visible poles places the cut so near the jump that a direct Green function estimate at shift 20 excludes equality. The proof applies to arbitrary measurable coefficients, their grid limits and each finite mesh. The left endpoint trace cannot have only one pole.

Here we need a relative version. For some \(k_0<\infty,\ c_0>0\) independent of the grid and both fields,
\[
             \max_{j\le k_0}|W_i^{s_j}|\ge c_0 d_i .
 \tag{4}
\]
In the continuum take \(F_s=-a v_s'\), so \(W^s=g F_s-v_sF_1\). The derivative of W is e. At and to the right of the jump, integrating e from the right gives a strictly positive W for \(s>1\). This includes the last forced face in the discrete case.

At a fixed interior cut strictly inside the source, a common zero of W for all selected shifts implies by analyticity that \(F_s/v_s=F_1/g\) at every \(s>0\). This ratio tends to zero as \(s\to\infty\). On a fixed grid this follows by expanding \(v_s=U/s+O_N(s^{-2})\) on two forced cells. For the continuum put \(b=1/4\). On \([0,b]\) let z solve \(-(az')'+sz=0\), zero flux at 0, \(z(b)=1\). Positivity and iteration of the integral equations from any \(x<b\) give \(1\ge z(x)\cosh((b-x)\sqrt{s/3})\). In fact \(az'\ge0\), and each pair of integrations contributes at least \(s/3\) times the preceding even power integral. Comparison gives
\[
 \frac{2(1-z)}{s+20}\le v_s\le 2/s.
\]
On a compact interval inside the forced region, \(v_s=2/s+O(s^{-2})\) and \(F_s'=O(s^{-1})\). Average \(v_s'=-F_s/a\) over length \(s^{-1/2}\) ending at x. The bound on the value difference and the variation of F there give \(F_s(x)=O(s^{-3/2})\). Thus a common relative zero forces a common flux zero, already excluded.

For uniformity take any sequence violating (4) with the number of shifts tending to infinity and relative maxima tending to zero. The [compactness argument](../../work/replication/hidden_flux.md#uniformity-and-refinement) gives convergence of the fields, fluxes and cut positions on a fixed grid or in a continuum limit. If the cuts approach 1, \(W^s/d_i\to(s-1)g(1)v_s(1)>0\). At 0, vanishing of \(W^s/d_i\) implies
\(2(g(0)-v_s(0))=(s-1)g(0)v_s(0)\).
Analyticity would give \(v_s(0)=2/(s-1+2/g(0))\) on the positive axis, the excluded single pole. This proves (4). By (2), (3) holds by any k with \(k\ge k_0\) and \(2^{-k}\le c_0\).

## Fit and prediction

Let \(P_0\) subtract the spatial mean. Over \(1/12\le R'_i\le 1/(0.3m^2)\), minimize
\[
 \sum_{j=1}^k\left\|P_0\left(
 \frac{\widehat v_{s_j}}{\widehat g}
 + h\sum_{i<\,\cdot}R'_i\widehat W_i^{s_j}\right)\right\|_h^2 .
 \tag{5}
\]
The inner prefix is a cell vector. Write \(\widehat R\) for any minimizer. The true R lies in this box and yields objective \(O(k\delta^2)\) by (1), (2) and the lower bound on both denominators. Subtracting the two residuals gives
\[
 \|B^s\|_h\le C\sqrt k\,\delta,\qquad
 B^s=P_0\left(h\sum_{i<\,\cdot}(\widehat R_i-R_i)\widehat W_i^s\right).
 \tag{6}
\]
An approximate minimizer within \(\delta^2\) of the optimum also suffices. At zero noise the constraints identify R exactly by (3).

For any positive pair \((G,R')\) in the same boxes define
\[
 A(G,R')=G^{-1}h^{-2}D^\top (R')^{-1}D G^{-1}
          +\operatorname{diag}(U/G-1).
 \tag{7}
\]
The observed anchor is used only as a diagonal factor. The identity \(A=A(g,R)\) follows by matching off-diagonals and applying both operators to g. Predict \(hU^\top\exp[-T A(\widehat g,\widehat R)]U\). Clipping the result to \([0,1]\) is allowed. This fitted matrix may have eigenvalues down to \(-1\). We never require its diagonal to describe admissible cell reactions.

## Uniform heat error

Put \(z=1+\zeta\) where \(\zeta\) runs on the unit arc between angles \(\pm 2\pi/3\) through 1 and the rays beyond it. For each pair define
\[
 K=h^{-2}D^\top (R')^{-1}D+\operatorname{diag}(UG+\zeta G^2),
 \qquad y=K^{-1}UG,\quad F_i=(R'_i)^{-1}D y_i/h .
\]
Then the scalar resolvent equals \(h(UG)^\top y\). The bounds on G and \(R'\) and the angle between the positive form and the mass term imply
\[
 \|y\|_h+\|Dy/h\|_h+\|y\|_\infty\le C,\quad
 |F_i|\le C(1+|\zeta|)d_i,\quad
 |F_i-F_{i-1}|\le Ch(1+|\zeta|).
\]
Indeed multiply the equation by the conjugate of y, rotate the two terms by half the argument of \(\zeta\), and use \(|\zeta|\ge1\). The supremum bound follows by summing first differences from a cell of at most RMS size. The flux bounds follow by summing its recurrence from either endpoint. All estimates apply also to the fitted matrix, with no derivative bound on \(\widehat g\).

Use hats on the fitted quantities. The difference of the two scalar resolvents equals
\[
 h[U(\widehat g-g)]^\top(\widehat y+y)
 -h y^\top\operatorname{diag}(U(\widehat g-g)+\zeta(\widehat g^2-g^2))\widehat y
 +h\sum_i(\widehat R_i-R_i)F_i\widehat F_i .
 \tag{8}
\]
This is the symmetric resolvent identity, with transposes for analytic continuation. The first two terms cost \(O((1+|\zeta|)\delta)\).

Write \(J_i=F_i\widehat F_i,\ \tau=2^{-k},\
 S_i=\sum_s(\widehat W_i^s)^2,\ M_i=\max(S_i,\tau^2d_i^2/4)\).
Use the weights \(b_i^s=J_i\widehat W_i^s/M_i\), set to zero at the two endpoints. The unexplained fraction \(1-S_i/M_i\) vanishes unless \(8\delta\sqrt{d_i}\ge\tau d_i/2\) by (3). On those faces,
\(d_i^2\le16\delta d_i^{3/2}/\tau\).
Hence replacing J in (8) by \(\sum_s b^s\widehat W^s\) costs at most \(C_k(1+|\zeta|)^2\delta\) using just the box bounds.

The weights have consecutive increments at most \(C_k(1+|\zeta|)^2 h\). Indeed \(\widehat W=O(d_i)\) with increments \(O(h)\) from the clipped primitive. With the common factor \((1+|\zeta|)^2\) suppressed, the numerator is \(O(d_i^3)\) with increments \(O(hd_i^2)\). The denominator is bounded below by \(\tau^2 d_i^2/4\) with increments \(O_k(hd_i)\). Neighboring positive distances are comparable. The size \(O_k(d_i)\) handles the first and last increment. Summing by parts now gives
\[
 h\sum_i b_i^s(\widehat R_i-R_i)\widehat W_i^s
 =\sum_{j=1}^N(b_{j-1}^s-b_j^s) B_j^s
 =O_k((1+|\zeta|)^2\delta)
\]
by (6). The bounded stopping index makes the constant uniform. Finally integrate (8) times \(e^{zT}/(2\pi i)\) on the shifted contour from the lower ray to the upper. Both spectra are in \([-1,\infty)\), and the exponential decay on the rays dominates the polynomial factor. This proves the theorem.

The argument predicts a smoothed scalar without stable pointwise differentiation. The floor m and the proof constants are conservative. The theorem gives no practical precision budget, lower bound on the minimum number of fields, or timing comparison for this algorithm.

## Independent checks and scope

The [visibility audit](../../work/replication/visibility_critique.md) checks the spectral and boundary steps. An [independent derivation](../../work/replication/integrated_check.md) uses the positive anchor resolvent and Fourier inversion for the heat step. It also gives a sharper anchor floor and a way of evaluating how much uncertainty remains near the endpoints. The [scalar comparison with reaction](../../work/replication/reaction_scalar.md) uses the same coefficient class, source and target.

Recovering two coefficients by eliminating a common potential from internal readings has precedents. [Cen and Zhi Zhou](https://arxiv.org/abs/2308.03433) analyze decoupled coefficient recovery by least squares from two internal observations. [Bal and Uhlmann](https://www.stat.uchicago.edu/~guillaumebal/PAPERS/PAT-DIFF-09.pdf) study internal photoacoustic data with chosen boundary excitations. The question here concerns heat prediction with one fixed volume source, selectable real shifts, bounded rough coefficients and RMS errors. No priority claim about the transform is made.
