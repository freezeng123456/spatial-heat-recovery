# A mesh-independent bound for a fixed physical heat response

**One complete shifted solution suffices on a conservative interval.** Fix positive time T. On \([0,1]\) take \(N\in4\mathbb N\) equal cells with insulating ends. The unknown conductivity on face i is \(a_i\in[a_-,a_+]\) with \(0<a_-\le a_+<\infty\). Put
\[
 A=N^2D^\top\operatorname{diag}(a_i)D,\quad (Dv)_i=v_i-v_{i+1},
 \qquad u_j=\frac{2}{\sqrt N}\mathbf1_{j\le N/4}.
\]
This u represents a fixed physical source and readout \(2\mathbf1_{[0,1/4]}\) in mass-normalized coordinates. The output in every experiment below is the **same scalar**
\[
 P(a)=u^\top e^{-TA}u.
\]
The vector oracle reports \(x=(I+TA)^{-1}u\), one normalized resolvent at shift \(1/T\). The scalar oracle reports \(u^\top s(sI+A)^{-1}u\) at each chosen positive frequency s.

**Theorem.** There is a finite \(C=C(T,a_-,a_+)\) such that for every mesh and every two admissible fields
\[
 |P(a)-P(\widetilde a)|\le
 \frac{C}{\sqrt N}\sum_{j=1}^N|x_j-\widetilde x_j|
 \le C\|x-\widetilde x\|_2.                                 \tag{1}
\]
The bound is independent of the mesh and any smoothness of the conductivity. Componentwise error in physical values is the error in \(\sqrt N x_j\). Holding a componentwise error bound fixed instead on the normalized coordinates changes the noise experiment. Known masses and the conservative zero-reaction model are used in the proof. The full-vector **output** theorem for arbitrary operators does not imply (1).

## Exact recovery and a stable estimator

Write \(C_i=TN^2a_i\), \(B=TA\), \(h_i=x_i-x_{i+1}\), \(Z_i=\sum_{j\le i}(u_j-x_j)\), \(Z_0=Z_N=0\). Summing the resolvent equation over prefixes gives
\[
 C_i h_i=Z_i,\qquad
 2Z_i-Z_{i-1}-Z_{i+1}+Z_i/C_i=(Du)_i.                      \tag{2}
\]
The Dirichlet tridiagonal operator in (2) has strictly positive inverse, by the minimum principle. Hence \(Z_i,h_i>0\) on every interior face. The ratio \(Z_i/h_i\) determines \(C_i\).

The exact set of feasible solution vectors is the closed convex polytope
\[
 \sum x_j=\sum u_j,\quad h_i\ge0,\quad
 TN^2a_-h_i\le Z_i\le TN^2a_+h_i.                          \tag{3}
\]
For sufficiency choose the stated ratio at positive differences and any allowed coefficient where both sides are zero. The prefix identities imply the resolvent equation, and (2) then rules out zeros. The apparent freedom in this construction is never needed. For a state with norm error at most \(\delta\), Euclidean projection onto (3), followed by the ratios and heat evaluation, gives error at most \(C\delta\) in exact arithmetic by projection nonexpansiveness. A computed feasible state within distance d of the reported vector gives \(C(\delta+d)\) before accounting for the final heat calculation. The claim concerns the heat value. The recovered individual conductivities can be ill-conditioned.

## Uniform flux and smoothing estimates

Normalize time by T, put \(p(t)=e^{-tB}u\), and write \(X(s)=(sI+B)^{-1}u\). The semigroup preserves positivity and constants. Moreover \(D p(t)\ge0\) since its generator \(-DD^\top\operatorname{diag}(C_i)\) has nonnegative off-diagonals and \(Du\ge0\). Thus \(0\le p_j(t)\le2/\sqrt N\). Write \(g_i(t)=(D p(t))_i/h_i\), \(\phi_i(s)=(D X(s))_i/h_i\). Then \(g_i\ge0\), \(\phi_i\) is its Laplace transform and \(\int_0^\infty e^{-t}g_i(t)dt=1\).

Put \(m=N/4,\ l_i=\min(i,N-i)\). Comparison with the smallest allowed conductance in (2) gives
\[
 Z_i\ge\frac{2}{\sqrt N}
 \frac{\sinh(\kappa\min(i,m))\sinh(\kappa(N-\max(i,m)))}
 {\sinh\kappa\,\sinh(N\kappa)}\ \ge\ c\,l_i/\sqrt N,         \tag{4}
\]
where \(2(\cosh\kappa-1)=1/(TN^2 a_-)\). Indeed the displayed Green function solves the constant-coefficient recurrence with zero boundary values and unit jump, and \(N\kappa\le1/\sqrt{Ta_-}\). For the second inequality use \(\sinh v\ge v\) and \(\sinh v/v\) bounded on this fixed interval. In the other direction \(0<Z_i\le 2 l_i/\sqrt N\) by preservation of total mass and the component bounds.

For \(t\in[1/2,1]\) and \(k=0,1,2\), spectral calculus gives \(\|p^{(k)}(t)\|_2+\|B^{1/2}p^{(k)}(t)\|_2\le C'\). For any v,
\[
 \|v\|_\infty\le N^{-1/2}\|v\|_2+
 \sqrt N\|Dv\|_2\le N^{-1/2}\left(\|v\|_2+
 (Ta_-)^{-1/2}\|B^{1/2}v\|_2\right).
\]
The time-dependent flux \(C_i(Dp(t))_i=-\sum_{j\le i}p'_j(t)=\sum_{j>i}p'_j(t)\) and its derivative are therefore bounded by \(C'l_i/\sqrt N\). Dividing by (4) shows that \(g_i\) and \(g'_i\) are uniformly bounded on \([1/2,1]\). The functions \(\sqrt N p_j\) and their derivatives have the same bounds. Only the undifferentiated \(g_i,\sqrt N p_j\) are asserted to have bounded \(L^1\) norm on \([0,1]\) by positivity and the resolvent identities.

For any two of these undifferentiated functions, the convolution and its first derivative at one are uniformly bounded. Split the convolution at half the current time, writing the two terms as \(\int_0^{t/2}v(r)w(t-r)dr\) and its interchange. The undifferentiated early factor is integrable, and the later factor and its derivative are bounded. The two moving-endpoint terms add to \(v(1/2)w(1/2)\).

## A cancellation for the scalar output

Take a variation v along the line between two feasible vectors in (3). It has zero sum. From the ratio formula and inverse differentiation,
\[
 \partial_v\big(u^\top X(s)\big)
 =-\sum_{i<N}(\partial_v C_i)((DX(s))_i)^2
 =\sum_{i<N}\left[Z_i(v_i-v_{i+1})+h_i\sum_{j\le i}v_j\right]\phi_i^2 .
\]
Set \(\phi_0=\phi_N=0\). Since \(Z_i\phi_i=\sum_{k\le i}(u_k-sX_k)\), the coefficient of \(v_j\) becomes
\[
 (u_j-sX_j)(\phi_j+\phi_{j-1})+
 (x_j-u_j)\phi_j\phi_{j-1}+
 \sum_{i\ge j}^{N-1} h_i\phi_i^2 .                           \tag{5}
\]
The identity follows by expanding \(Z_j\phi_j^2-Z_{j-1}\phi_{j-1}^2\). It removes the large edge coefficients before any bound is taken.

Invert (5) at time one. The term \(sX_j\phi_i\) gives the derivative of \(p_j*g_i\) there, since that convolution starts at zero. The first two terms cost at most \(C'/\sqrt N\) by the bounds just proved. The remaining sum costs at most \(C'\sum h_i\le 2C'/\sqrt N\) by monotonicity. These finite matrix identities may be differentiated under the Laplace transform, or verified from the matrix exponential variation formula. Every coefficient in the derivative of P is bounded by \(C'/\sqrt N\) uniformly along the feasible line. Integration gives (1).

## When the error is measured by the linear-system residual

If the reported state \(z\) satisfies \(\|(I+B)z-u\|_2\le\delta\), the state error is at most \(\delta\) because \(B\succeq0\). There is also an inexpensive reconstruction for this stronger error model. Recenter z by a constant so its sum matches u. The residual then has zero mean and no larger norm. Form \(\widehat Z_i,\widehat h_i\) as above and choose an allowed \(\widehat C_i\) minimizing \(|\widehat Z_i-\widehat C_i\widehat h_i|\) separately. This is a clipped ratio, with either endpoint allowed at zero slope.

Summing the centered residual over the shorter side of each face gives \(|\widehat Z_i-C_i\widehat h_i|\le\sqrt{l_i}\delta\). Moreover \(|\widehat Z_i-Z_i|\le\sqrt{l_i}\delta\). Hence
\[
 |(\widehat C_i-C_i)h_i|
 \le 2\sqrt{l_i}\delta+|\widehat C_i-C_i|\,|\widehat h_i-h_i|
 \le C'\sqrt{l_i}\delta
\]
because \(C_i|\widehat h_i-h_i|\le 2\sqrt{l_i}\delta\) and the contrast is bounded. Dividing by (4) gives \(|\widehat a_i-a_i|\le C'\delta\sqrt{N/l_i}\). The average error over faces is \(O(\delta)\). For any two allowed fields Duhamel's formula bounds their scalar heat discrepancy by
\[
 TN^2\sum_i|\widehat a_i-a_i|\,h_i\widehat h_i
 (g_i*\widehat g_i)(1)\le \frac{C'}{N}\sum_i|\widehat a_i-a_i| .
\]
Indeed \(h_i,\widehat h_i\le C'N^{-3/2}\) by (2). Thus the clipped algorithm has mesh-independent \(O(\delta)\) scalar error under the residual model. It has no such proof for arbitrary state noise. The full projection in (3) covers that case.

A common shift \(s=1/T\) has matrix condition number of order \(1+TN^2\) for fixed positive conductivity bounds. A specified residual tolerance therefore needs to be checked in finite precision, even though the ideal state-to-output map is stable. This result assumes exact arithmetic in the reconstruction and does not price reading an N-component vector as one scalar.
