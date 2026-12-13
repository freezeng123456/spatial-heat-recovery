# Adding bounded reaction leaves both scalar error coefficients unchanged

The [vector theorem](../../outputs/Renewal/reaction.md) allows arbitrary cell reactions in \([0,20]\). Here the observer gets only \(H(s)=u^\top s(sI+A)^{-1}u\) from the very same problem. The [scalar upper proof](log_gap_upper.md) for the conservative class transfers with \(d=1\). The lower examples are conservative, so both logarithmic coefficients for the error and the leading reading-count comparison transfer. The count lower bound is discussed in [the fixed-record proof](path_shift_random.md). This note gives the extra denominator estimate needed for that transfer. The factor at zero must be retained because the ground eigenvalue can approach zero.

Let \(x_j\), \(0\le j<N\), be the increasing eigenvalues of \(TA\), and \(y_j\) those for the same conductivities and zero reaction. Thus \(y_0=0,\ y_j\le x_j\le y_j+TQ,\ Q=20\). Set
\[
 J(w)=\frac{\prod_{j=0}^{N-1}(w^2+x_j)}
                  {\prod_{j=1}^{N-1} y_j},
 \qquad \alpha=(Ta_-)^{-1/2}.
\]
All coefficients in the numerator polynomial in \(w^2\) are nonnegative. The conservative determinant bound at radius \(\sqrt{|w|^2+TQ}\) gives
\[
 |J(w)|,\quad |J(w)H(w^2/T)|\le C(1+|w|)^2 e^{\alpha |w|}.
\]
For the second expression expand in orthonormal eigenvectors. Each summand replaces one factor \(w^2+x_j\) by \(w^2\) with weights summing to one. For any two fields take \(F=J_1 J_2(H_1-H_2)/2\), with the responses evaluated at \(w^2/T\). This is an even polynomial with \(F(0)=0\) even when just one field has a stationary mode. It satisfies both bounds (3) of the upper proof with \(\tau=2\alpha\), including the noise factor at the measured arguments.

## Lower bound on the parabolic inversion contour

Write \(h=1/N,\ b_i=Ta_i\). March from \(v_1=1,\ p_0=0\) by
\[
 p_i=p_{i-1}+h(w^2+Tq_i)v_i,\qquad
 v_{i+1}=v_i+h p_i/b_i\quad(i<N).
\]
The last update is for \(p_N\) alone. Then
\((w^2+TA)v=h^{-1}p_N e_N\), where the first summand on the left denotes the scalar times the identity. We have \(p_N=J(w)\). Indeed its zeros in \(w^2\) are the simple negative eigenvalues including zero if present, since a Neumann eigenvector cannot vanish at the first cell and the Jacobi recurrence fixes its scale. The leading coefficient is \(h^{2N-1}/\prod b_i\), the reciprocal of \(\prod_{j\ge1} y_j\). The latter identity follows by factoring the conservative nonzero spectrum onto the faces and using \(\det(DD^\top)=N\).

Take \(w=1+i t,\ R=|w|\ge1\). Each shear and its inverse in coordinates \((v,p/R)\) has norm at most \(1+C h R\). Hence
\[
                   |v_N|+|p_N|/R\ge e^{-C R}.
\]
For any \(x\ge0\), \(|w^2+x|\ge R\operatorname{Re}(w+x/w)=R+x/R\). The spectral expansion therefore bounds
\[
 |v_N|\le R|p_N|\,h^{-1}e_N^\top(I+TA)^{-1}e_N\le C R|p_N|.
\]
For the last inequality use
\[
 |v_N|^2\le 2\|v\|_h^2+2\|Dv/h\|_h^2
 \le C h v^*(I+TA)v
\]
by telescoping from a cell of no more than RMS magnitude, then take the supremum in the variational formula for endpoint evaluation. Thus \(1/|J(1+it)|\le C R e^{C R}\), uniformly over all meshes and coefficients. There is no spacing assumption on neighboring eigenvalues.

## Consequence

The half-disk continuation, parabolic inversion and both weighted node designs in [the upper proof](log_gap_upper.md#continuation-from-real-data-and-heat-inversion) now apply unchanged. That argument uses only F, its real and complex growth bounds, its zero at the origin, the lower determinant bound on this contour and unit total spectral mass. In particular the scalar midpoint of the feasible range obeys
\[
 \log(E_\delta/\delta)
 =\frac{4}{\pi^2 T a_-}\left(\ell^2-2\ell\log\ell\right)+O(\ell),
 \qquad \ell=\log\log(1/\delta)
\]
for whole-record minimax error with the supremum over grids. Here the equality combines the upper estimate with [the conservative lower construction](two_layer_audit.md). The quotient of the minimax error by \(\delta\) diverges. The [integrated vector algorithm](../../outputs/Renewal/reaction.md) keeps this quotient bounded. The two estimators have different amounts of spatial data and different computational demands. This comparison counts information only.
