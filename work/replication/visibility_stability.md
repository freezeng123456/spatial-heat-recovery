# Scalar heat stability from a finite family of shifted fields

[Flux visibility](hidden_flux.md) and its [Wronskian extension](visibility_critique.md#a-wronskian-with-one-fixed-shift) imply a stability bound for the **same scalar heat response** when both conductivity and killing vary. This argument does not reconstruct the coefficients pointwise.

## Claim and access model

Use the interval and equal-cell Neumann grids of [hidden_flux.md](hidden_flux.md), including the bounds on \(a,q\) and \(f=\mathbf1_{[0,1/4]}\). On a grid use cell inner product \(h\sum_i u_i v_i\), interior face inner product \(h\sum_{i=1}^{N-1}K_iL_i\), and the gradient and divergence
\[
 (\nabla u)_i=(u_{i+1}-u_i)/h,\qquad
 (\operatorname{div}K)_i=(K_i-K_{i-1})/h,\qquad K_0=K_N=0 .
\]
On the continuum both differential operations are spatial derivatives. Compare two admissible operators \(A,\widetilde A\) on the same domain or grid, using a tilde for the second profile. Observe the full fields \(v_s=(s+A)^{-1}f\) at a fixed \(r>0\) and at the finite shifts \(s_1,\dots,s_m\) of the Wronskian bound. For every fixed \(T>0\),
\[
 \left|\left\langle f,(e^{-TA}-e^{-T\widetilde A}) f\right\rangle\right|
 \le C_T\,\delta,\qquad
 \delta=\max_{s\in\{r,s_1,\dots,s_m\}}\|v_s-\widetilde v_s\|_2 . \tag{1}
\]
The constant can depend on the selected shifts, visibility constant and coefficient bounds. It is independent of the profiles and mesh. On a grid the unit Euclidean input \(u=2\sqrt h f\) multiplies the displayed scalar by four and each physical norm of field differences by two when expressed as a Euclidean norm for the corresponding shifted solution with input \(u\).

The theorem compares exact data sets. If both fit common observed vectors to \(L^2\) tolerance \(\epsilon\), then \(\delta\le 2\epsilon\). If both instead fit those vectors with absolute \(L^2\) equation residual at most \(\eta\) per shift, then \(\delta\le 2\eta/\min_s s\) by nonnegativity. This gives a bound on the diameter of feasible scalar answers. It supplies no efficient algorithm for finding a feasible profile, number of shifts, practical constant, or bound on rounding error during a shifted solve.

## Removing the unknown killing term

Let \(w=v_r,\ m_0=w^2,\ c_0=fw-rw^2\). Define \(\kappa=aw^2\) in the continuum and \(\kappa_i=a_i w_iw_{i+1}\) on faces. All anchors have a common strictly positive lower bound. Otherwise the compactness and positivity proof in [hidden_flux.md](hidden_flux.md#uniformity-and-refinement) gives a limit with a zero, including at an endpoint or on a fixed grid. The anchors also have a common upper bound and bounded gradients. Consequently \(\kappa\) and its reciprocal are bounded. The \(L^2\) differences of \(m_0,c_0\) from their tilded versions are bounded by \(C\delta\).

Let \(E_A\) be the energy form of \(A\). For test fields \(U,V\) one has exactly
\[
 E_A(wU,wV)=\langle\kappa\nabla U,\nabla V\rangle+\langle c_0 U,V\rangle=:B(U,V).
\]
Indeed subtract \(E_A(w,wUV)\) on the left. The potential cancels and the remaining gradient product has weight \(aw^2\), or \(a_iw_iw_{i+1}\) by expansion of one face. The subtracted form is \(\langle f-rw,w UV\rangle\) by the anchor equation.

Put \(U(t)=e^{-tA}f/w,\ K(t)=\kappa\nabla U(t)\). Then
\[
 \langle m_0\partial_tU,V\rangle=-B(U,V),\qquad
 \operatorname{div}K=m_0\partial_t U+c_0 U ,
\]
with zero endpoint flux. For each observed shift put \(R_j=v_{s_j}/w\) and \(W_j=\kappa\nabla R_j\). These are precisely the Wronskians from the visibility bound, including on each discrete face. Hence
\[
 \operatorname{div}W_j=(s_j-r)wv_{s_j}+f(v_{s_j}-w),\qquad
 \|R_j-\widetilde R_j\|_2+\|W_j-\widetilde W_j\|_\infty\le C\delta . \tag{2}
\]
The second estimate follows by the bounded positive denominator for the ratio and integration or summation of the divergence from zero for the flux. All \(W_j\) are uniformly Lipschitz on faces, with zero endpoints. For \(d(x)=\min(x,1-x)\), the Euclidean length of the vector \(W=(W_1,\ldots,W_m)\) obeys \(c d(x)\le |W(x)|\le C d(x)\) in the interior since \(x(1-x)\ge d(x)/2\).

## Bounds at short and positive times

The maximum principle gives \(\|U(t)\|_\infty\le C\). Uniformly for \(0<t\le T\),
\[
 \|\partial_t U(t)\|_2+\|\operatorname{div}K(t)\|_2\le C_T t^{-3/4}. \tag{3}
\]
For \(t\le 1/16\), approximate the source by a ramp \(p\) which decreases linearly from one at \(b\) to zero at \(b+\ell\) with \(\ell=\sqrt t\), and agrees with \(f\) elsewhere. On grids take cell averages, which preserve the original step because \(b\) is a face. Then
\(\|f-p\|_2\le\sqrt\ell\) and \(\|A^{1/2}p\|_2\le C\ell^{-1/2}\).
For the latter grid estimate, differences of neighboring averages divided by \(h\) are averages of the continuum derivative over one cell and a translation by a uniform distance in \([0,h]\). Jensen's inequality and summing disjoint translated cells give \(\|\nabla p\|_2\le\|p'_{\rm continuum}\|_2\), even for \(\ell<h\). The spectral theorem now gives
\[
 \|Ae^{-tA}f\|_2
 \le C(t^{-1}\sqrt\ell+t^{-1/2}\ell^{-1/2}) .
\]
For larger \(t\) the usual \(C/t\) bound suffices. This proves (3).

For \(T/2\le \tau\le T\) one has
\[
 \|\operatorname{div}K(\tau)\|_\infty\le C_T,\qquad |K(\tau,x)|\le C_T d(x).
 \tag{4}
\]
Indeed \(Ae^{-\tau A}f\) and its gradient are uniformly bounded in \(L^2\), by the spectral bounds through \(A^{3/2}\) and ellipticity. The one-dimensional estimate \(\|z\|_\infty\le\|z\|_2+\|\nabla z\|_2\) follows by starting at a point with value at most the root mean square in absolute value and integrating or summing. Thus the divergence formula gives (4). The same bounds apply to the second profile.

## Endpoint estimate for the diffusion term

Consider \(0<t\le T/2\), put \(\tau=T-t,\ L=\widetilde K(\tau)\), and abbreviate \(K=K(t)\). Define on interior faces or points
\[
 \Psi=K L\, W/|W|^2 ,
\]
and set it to zero at the endpoints. We claim
\[
 \|\Psi\|_2+\|\operatorname{div}\Psi\|_2\le C_T\|\operatorname{div}K\|_2 . \tag{5}
\]
Write \(F=L W/|W|^2\). Then \(|F|\le C_T\) and \(|F'|\le C_T/d\) almost everywhere in the continuum by (4) and visibility. Since \(K\) vanishes at both ends, \(\Psi\) tends to zero at each end. The product rule and \(\|K/d\|_2\le 2\|K'\|_2\) prove (5), using the one-dimensional Hardy inequality on each half-interval. For example, integration by parts on the left half bounds \(\int |K|^2/x^2\) by \(2\int |K||K'|/x\), since the upper boundary term is nonpositive and \(|K(x)|^2/x\to0\) at zero.

On the grid, the identity
\[
 \left|z/|z|^2-y/|y|^2\right|=|z-y|/(|z||y|)
\]
implies \(|F_i-F_{i-1}|\le C_T h/d_{i-1}\) for adjacent interior faces, by first differencing \(L\) while holding \(W_{i-1}\) fixed, then differencing the inverted vector with multiplier \(L_i\). Thus
\[
 |(\operatorname{div}\Psi)_i|\le C_T\big(|(\operatorname{div}K)_i|+|K_{i-1}|/d_{i-1}\big)
\]
for the interior pairs. For the two end cells the first term alone suffices by \(|\Psi|\le C_T|K|\). The discrete Hardy bound follows by applying the continuous one to the linear interpolant \(P\) of the face values. On a face \(i\le N/2\), integrate on \([x_{i-1},x_i]\), where \(d(x)\le d_i\) and \(\int |P|^2\ge h|K_i|^2/4\) by minimizing over the other endpoint. For \(i>N/2\) use \([x_i,x_{i+1}]\). These intervals have disjoint interiors, and \(\|P'\|_2=\|\operatorname{div}K\|_2\), proving (5) also on every mesh.

Now the coefficient difference in the diffusion form satisfies
\[
\begin{aligned}
 \langle(\widetilde\kappa-\kappa)\nabla U(t),\nabla\widetilde U(\tau)\rangle
 &=\langle K L,\kappa^{-1}-\widetilde\kappa^{-1}\rangle\\
 &=\sum_j\left\langle\Psi_j,\nabla(R_j-\widetilde R_j)
             +(\widetilde W_j-W_j)/\widetilde\kappa\right\rangle .
\end{aligned}
\]
This uses only \(W_j/\kappa=\nabla R_j\) and its tilded version. Integration or summation by parts moves the gradient onto \(\Psi_j\) with no boundary term. Equations (2), (3) and (5) bound the result by \(C_T\delta t^{-3/4}\). For \(t\ge T/2\) use the same argument with \(K\) as the smooth positive-time factor, yielding \(C_T\delta(T-t)^{-3/4}\).

## Comparison of the two heat responses

Set \(H(t)=\langle w\widetilde w\, U(t),\widetilde U(T-t)\rangle\). Write \(V=\widetilde U(\tau)\), \(V_\tau=\partial_\tau\widetilde U(\tau)\) and \(U=U(t)\). For \(0<t<T\),
\[
 H'(t)=\widetilde B(V,U)-B(U,V)
  +\langle (w\widetilde w-m_0)\partial_t U,V\rangle
  +\langle (\widetilde m_0-w\widetilde w)U,V_\tau\rangle .
\]
The diffusion part was just bounded. The potential difference contributes at most \(C\delta\) because \(U,V\) are bounded. Each remaining term uses \(L^2\) closeness of the weights, the \(L^2\) time derivative bound (3), and the other field's uniform bound. Therefore
\[
 |H'(t)|\le C_T\delta\big(1+t^{-3/4}+(T-t)^{-3/4}\big).
\]
The right side is integrable. Strong continuity gives \(H(T)-H(0)\) equal to the left-hand scalar difference in (1) before taking the absolute value. This proves (1).
