# Convex reconstruction for a fixed scalar heat observation

Let \(h=1/N\), \(x_i=ih\), \(d_i=\min(x_i,1-x_i)\), and use \(\langle f,k\rangle_h=h\sum_j\overline f_j k_j\) on the cells. The edges have indices \(1,\ldots,N-1\). Write \(D z_i=z_i-z_{i+1}\). Assume

\[
 A=h^{-2}D^*\operatorname{diag}(a)D+\operatorname{diag}(q),\quad
 0.3\le a_i\le 3,\quad 0\le q_j\le20,\quad
 U_j=2\,\mathbf1_{j\le N/4}.
\]

Here \(D^*\) is the ordinary transpose. At a fixed finite set of positive shifts observe \(v_s=(sI+A)^{-1}U\) to RMS error at most \(\delta\) per shift, including \(g=v_1\). Use \(S\) for the nonanchor shifts. Set

\[
 W_i^s=h^{-1}a_i(g_{i+1}v_{s,i}-g_i v_{s,i+1}),\qquad
 c_* = \min_{1\le i<N}\max_{s\in S}|W_i^s|/d_i .
\]

**Result.** If \(c_*\ge c>0\) uniformly, the box-constrained linear least-squares method below recovers
\(H=\langle U,e^{-TA}U\rangle_h\), \(T=0.08\), to error \(O_{S,c,T}(\delta)\), uniformly in \(N\). There is also an observable error bound without assuming or knowing \(c\). Neither the fitting method nor its stability proof differentiates a noisy anchor. This is an upper bound for a scalar on this path class. It gives no lower bound, precision guarantee for unverified arithmetic, or CPU advantage.

## Transform and data

Use a common lower bound \(m=1/(42\cosh\sqrt{70})\) on \(g\). Indeed the maximum principle gives \(0\le v_s\le 2/s\), and summation gives \(h\sum_j(1+q_j)g_j=1/2\), so \(\max g\ge1/42\). At an index \(k\) of minimum \(g\), let \(J_i=a_i Dg_i/h\), with zero end fluxes. We have \(J_{k-1}\ge0\) and \(J_i-J_{i-1}=h(U_i-(1+q_i)g_i)\). Thus for \(j\ge k\),

\[
 g_{j+1}\le g_j+70h^2\sum_{r=k}^j g_r .
\]

The dominating equality sequence starting at one is
\(y_n=\cosh((n+1/2)\theta)/\cosh(\theta/2)\), \(\cosh\theta=1+35h^2\), for \(n=j-k\). It is bounded by \(\cosh\sqrt{70}\) through \(n=N-1\). Reversing the path gives the same left bound, proving the claim.

Clip the observations pointwise to \([m,2]\) for \(\hat g\) and \([0,2/s]\) for \(\hat v_s\). Clipping cannot increase their RMS errors. Put

\[
 G=\operatorname{diag}(g),\quad R_i=(a_i g_i g_{i+1})^{-1},\quad
 L(g,R)=h^{-2}D^*\operatorname{diag}(1/R)D+\operatorname{diag}(gU).
\]

Then \(1/12\le R_i\le R_+=1/(0.3m^2)\). As matrices,
\(G(A+I)G=L(g,R)\). The off-diagonals match by construction and both row sums equal \(gU\). Consequently \(B=(I+A)^{-1}=G L^{-1}G\). In particular, for \(y_s=v_s/g\),

\[
 W_i^s=(Dy_s)_i/(h R_i),\qquad W_i^s-W_{i-1}^s=h p_i^s,\qquad
 p^s=U(g-v_s)-(s-1)g v_s,
 \qquad W_0^s=W_N^s=0 .
\]

Use the clipped vectors in the formula for \(\hat p^s\), and define
\(w_i^s=h\sum_{j\le i}(\hat p_j^s-\operatorname{mean}(\hat p^s))\). This enforces zero flux at **both** ends. With \(\hat y_s=\hat v_s/\hat g\), define

\[
 E_s=4+2|s-1|(1+1/s),\quad Y_s=1/m+2/(s m^2).
\]

By the product inequality and the clip bounds,
\(\|\hat p^s-p^s\|_{2,h}\le E_s\delta\) and \(\|\hat y_s-y_s\|_{2,h}\le Y_s\delta\).
The centered prefix indicator has RMS \(\sqrt{x_i(1-x_i)}\). Hence
\[
 |w_i^s-W_i^s|\le E_s\delta\sqrt{x_i(1-x_i)}.
\]
The vector \(w_i=(w_i^s)_{s\in S}\) has a known finite difference bound \(L_w=\max_i |w_i-w_{i-1}|/h\), uniformly bounded by the clip bounds. Here and below, absolute values of vectors use Euclidean length.

## Linear fit and prediction

Write \((\mathcal I z)_j=h\sum_{i<j} z_i\) and \(P\) for projection off constants on the cells. Minimize over the box \([1/12,R_+]^{N-1}\)

\[
 J(r)^2=\sum_{s\in S}\|P(\hat y_s+\mathcal I(rw^s))\|_{2,h}^2.
\]

The free constant in each primitive is essential for RMS data. Using a single observed endpoint to fix it could cost \(\delta\sqrt N\). Prefix sums and the reverse cumulative sums for the adjoint take \(O(N|S|)\) per application. No iteration count follows from the stability result.

For the true \(R\), \(y_s+\mathcal I(R W^s)\) is constant, so
\[
 J(R)\le D_0\delta,\qquad D_0=\left(\sum_s(Y_s+R_+ E_s/2)^2\right)^{1/2}.
\]
For any feasible candidate \(\hat R\), set \(\epsilon=J(\hat R)+D_0\delta\). Then
\[
 \left(\sum_s\|P\mathcal I((R-\hat R)w^s)\|_{2,h}^2\right)^{1/2}\le\epsilon.
\]
An exact minimizer gives \(\epsilon\le2D_0\delta\). A feasible fit with verified residual of order \(\delta\) suffices.

Use \(\hat L=L(\hat g,\hat R)\), \(\hat B=\hat G\hat L^{-1}\hat G\), and predict
\[
 \hat H=e^T\langle U,\exp(-T\hat B^{-1})U\rangle_h .
\]
In transformed variables this is the flow \(\hat G^2 \dot z=-\hat L z\), \(z(0)=\hat G^{-1}U\), with output \(e^T\langle U,\hat Gz(T)\rangle_h\). Do not separately estimate \(q\) by differencing \(\hat g\). The fitted physical matrix \(\hat B^{-1}-I\) need not satisfy the original potential bounds. Its shift by \(I\) is positive definite, which suffices here.

## Why the integrated error controls this scalar

Let \(K=(\sqrt{2/m}+\sqrt{R_+})^2\), \(M=2+8K\). Both models satisfy
\[
 \|L^{-1}f\|_\infty\le K\|f\|_{1,h},\qquad
 \|Bf\|_\infty\le4K\|f\|_{2,h}.
\]
Indeed, for energy \(Q=\langle z,Lz\rangle_h\), some first-quarter cell has \(|z_j|\le\sqrt{2Q/m}\). The resistance bound and Cauchy–Schwarz give oscillation at most \(\sqrt{R_+Q}\). Apply this to \(Lz=f\) and use \(Q\le\|z\|_\infty\|f\|_{1,h}\).

Take bounded, possibly complex inputs \(f,k\) of sup norm at most one. Put \(z=L^{-1}Gf\), \(y=\hat L^{-1}\hat Gk\), and let \(F=Dz/(hR)\), \(H'=Dy/(h\hat R)\) be their fluxes, with zero end values. Both have increments bounded by \(Mh\) since, for instance,
\((F_i-F_{i-1})/h=g_i f_i-g_i U_i z_i\).
Thus \(|F_i|,|H'_i|\le M d_i\). The resolvent identity gives

\[
 \langle f,(B-\hat B)k\rangle_h
 =\langle(G-\hat G)f,y\rangle_h+
 \langle z,(\hat L-L)y\rangle_h+
 \langle z,(G-\hat G)k\rangle_h .
\]

The two outside terms and the potential contribution to the middle term are together at most \((4K+8K^2)\delta\) in absolute value. The remaining term is exactly
\[
 h\sum_{i=1}^{N-1}(R_i-\hat R_i) Q_i,\qquad Q_i=\overline F_i H'_i .
\]

For any \(\gamma>0\) define on interior edges
\[
 \nu_i=\max(|w_i|,\gamma d_i),\quad b_i=Q_i w_i/\nu_i^2,\qquad
 \beta_\gamma=h\sum_i d_i^2(1-|w_i|^2/\nu_i^2).
\]
Set \(b_0=b_N=0\). Then \(Q_i=b_i\cdot w_i+Q_i(1-|w_i|^2/\nu_i^2)\). The remainder contributes at most \(R_+ M^2\beta_\gamma\). The multiplier has a uniform difference bound
\[
 |b_i-b_{i-1}|\le h M^2 C_\gamma,\qquad
 C_\gamma=2/\gamma+(L_w+2\max(L_w,\gamma))/\gamma^2 .
\]
To check this, for adjacent interior indices \(i,j\) the map \(e_i=w_i/\nu_i^2\) satisfies
\[
 |e_i-e_j|\le h(L_w+2\max(L_w,\gamma))/(\nu_i\nu_j).
\]
Expand first with the larger denominator and use \(|w_\ell|\le\nu_\ell\). Take \(d_i\ge d_j\) and bound \((Q_i-Q_j)e_i\) by \(M^2h(d_i+d_j)/(\gamma d_i)\), then \(Q_j(e_i-e_j)\) by the previous estimate. On the outermost edges use \(|b_i|\le M^2d_i/\gamma\) directly.

For the principal term, let \(Z=P\mathcal I((R-\hat R)w)\), componentwise. Since \(Z_{i+1}-Z_i=h(R_i-\hat R_i)w_i\), summation by parts gives
\[
 h\sum_i(R_i-\hat R_i)b_i\cdot w_i
 =\sum_{j=1}^{N}(b_{j-1}-b_j)\cdot Z_j .
\]
Its magnitude is at most \(M^2 C_\gamma\epsilon\). By homogeneity we have proved
\[
 |\langle f,(B-\hat B)k\rangle_h|\le \mathcal E_\gamma\|f\|_\infty\|k\|_\infty,
 \quad
 \mathcal E_\gamma=(4K+8K^2)\delta+M^2(C_\gamma\epsilon+R_+\beta_\gamma).
\]

The distinction between bounded and merely RMS inputs matters here. For RMS inputs the elementary flux estimate would only be of order \(\sqrt{d_i}\).

## Heat transfer and certificate

Choose a smooth compactly supported scalar function \(\phi\) equal to \(\exp(T-T/x)\) on \(0<x\le4K\), extended by zero for \(x\le0\). This extension is smooth at zero. Both spectra lie in \((0,4K]\). With \(\phi(x)=(2\pi)^{-1}\int \widehat\phi(t)e^{itx}\,dt\), define
\[
 C_T=(2\pi)^{-1}\int_{\mathbb R}|\widehat\phi(t)|\,|t|(2+4K|t|)^2\,dt<\infty.
\]
For either resolvent,
\(\|e^{itB}U\|_\infty\le2+4K|t|\), because \(\|U\|_{2,h}=1\) and \((e^{itx}-1)/x\) has magnitude at most \(|t|\). Fourier inversion and Duhamel's formula insert \(B-\hat B\) once between two such vectors. This proves
\[
 \boxed{|H-\hat H|\le C_T\inf_{\gamma>0}\mathcal E_\gamma.}
\]
Any one positive \(\gamma\), or minimum over a chosen list, gives a valid upper bound. Changing \(\gamma\) needs no refit. The displayed constants are conservative, especially for the universal lower bound on \(g\). They certify a rate and can be too large for useful tolerances.

For a uniform \(c_*\ge c>0\), take \(\gamma=c/2\) in the proof, with \(E=(\sum_s E_s^2)^{1/2}\). A deficient edge \(|w_i|<\gamma d_i\) must satisfy \(d_i\le (2E\delta/c)^2=:\eta\), by the centered prefix bound. Therefore \(\beta_\gamma\le 2\eta^3\), since each end contributes at most \(\eta/h\) cells of weight at most \(h\eta^2\). This proves the stated linear stability for small \(\delta\), including perturbations concentrated on an endpoint. At zero noise a nondegenerate exact fit recovers \(R\) on every edge.

## Independently certifying the true excitation

If a true lower bound on \(c_*\) is wanted, the RMS prefix estimate alone loses relative precision at the first edge. Instead use the original flux equation to get a spatial Lipschitz constant for every true vector,
\[
 |Dv_{s,i}|/h\le L_s=\frac{2(s+20)/s}{2\cdot0.3}.
\]
Indeed \(|U-(s+q)v_s|\le2(s+20)/s\), and summation from the nearer of two zero-flux ends gains a factor at most \(1/2\).

Average the clipped observations over a contiguous block of \(k\) cells containing the cell of interest, with one-sided blocks at the ends. The pointwise errors of these averages are at most
\[
 \rho_s=\delta\sqrt{N/k}+L_s(k-1)/(2N).
\]
The first term follows from RMS error, the second from the largest mean distance within a block. For \(0<\delta\le1\), \(k=\lceil N\delta^{2/3}\rceil\) gives \(O_s(\delta^{2/3})\) uniformly, including when \(k=1\). Use \(k=1\) at zero error. This also supplies sharper pointwise lower bounds for \(g\) when the averages permit.

Form \(\bar p^s\) from the averages. Its uniform error is at most
\[
 m_s'=(2+2|s-1|/s)\rho_1+(2+2|s-1|)\rho_s .
\]
Now form \(\bar W_i^s\) from the **uncentered** left prefix of \(\bar p^s\) when \(x_i\le1/2\), and the negative right suffix otherwise, each multiplied by \(h\). The zero end conditions give \(|\bar W_i^s-W_i^s|\le d_i m_s'\). Thus
\[
 c_*\ge\min_i\max_s \left(|\bar W_i^s|/d_i-m_s'\right)_+ .
\]
This separate certificate converges at a mesh-independent rate and does not change the vectors in the fit. A zero lower certificate is inconclusive. The observable \(\beta_\gamma\) bound still applies.

## Precision and scope

For a shifted solve with true residual \(r_s=U-(sI+A)\tilde v_s\), RMS error is at most \(\|r_s\|_{2,h}/s\) since \(A\succeq0\). The residual must refer to the intended matrix and include arithmetic and representation error to justify this substitution. The bound on \(J\) may use an upper enclosure of the exact residual at the returned feasible candidate. For a continuous approximate transformed flow \(z_a\), the additional absolute output error is at most
\[
 e^T\left(\|\hat G z_a(0)-U\|_{2,h}+
 \int_0^T\|\hat G^{-1}(\hat G^2\dot z_a+\hat Lz_a)\|_{2,h}\,dt\right)
\]
by contractivity of \(e^{-t\hat B^{-1}}\). Add transformed jump norms for a discontinuous interpolant. Roundoff in evaluating the scalar or the residual certificates requires its own enclosure. Mesh-uniform dependence on observation error does not bound the cost of reliably resolving a shifted system with condition number growing as \(N^2\), or of minimizing the least-squares objective. No empirical comparison is made here.

## Appendix. A stronger consequence of the same estimates

The scalar proof above stands independently. In fact, with the same observations and assumptions one gets an RMS operator bound on the heat map. Here is the extra argument, which avoids claiming an RMS operator bound on the unsmoothed resolvent difference.

Take \(\|f\|_{2,h}\le1\) and \(\|k\|_\infty\le1\). The outer terms and potential bound are unchanged by Cauchy–Schwarz. For \(a_j'=(F_j-F_{j-1})/h\) we now have \(\|a'\|_{2,h}\le M\), \(|F_i|\le M\sqrt{d_i}\) and \(\|F/d\|_{2,h}\le\sqrt 6 M\) on interior edges. For the last inequality apply
\[
 \left|i^{-1}\sum_{j\le i} a_j'\right|^2
 \le 2i^{-3/2}\sum_{j\le i}\sqrt{j}\, |a_j'|^2
\]
to the left half and its reversal on the right. Sum using \(\sum_{i\ge j}i^{-3/2}\le3/\sqrt j\). The halves use disjoint increments if the middle edge is assigned to the left half.

For adjacent interior edges with \(d_i>d_j\), the same expansion of \(b_i-b_j\) now gives
\[
 \frac{|b_i-b_j|}{h}
 \le\frac M\gamma\frac{|F_i-F_j|}{h}
 + M\left(\frac1\gamma+\frac{L_w+2\max(L_w,\gamma)}{\gamma^2}\right)\frac{|F_j|}{d_j}.
\]
At the two outer ends the first term suffices. Each smaller-distance interior edge occurs at most once as \(j\). Summation by parts thus gives the previous bilinear bound for RMS times sup norms, replacing \(C_\gamma\) and \(\beta_\gamma\) in \(\mathcal E_\gamma\) by
\[
 C'_\gamma=1/\gamma+\sqrt6\left(1/\gamma+(L_w+2\max(L_w,\gamma))/\gamma^2\right),\qquad
 \beta'_\gamma=h\sum_i d_i^{3/2}(1-|w_i|^2/\nu_i^2).
\]
Call the new bound \(\mathcal E'_\gamma\). Self-adjointness also gives it for sup times RMS. For \(\gamma=c/2\), \(\beta'_\gamma\le2\eta^{5/2}\).

Finally put \(X=B-\hat B\). In the Fourier Duhamel formula, the integrand after factoring out \(it\) and writing \(0\le\theta\le1\) contains
\(e^{it(1-\theta)B}X e^{it\theta\hat B}\). Subtract \(X\) inside this integral, since its total coefficient is \(\phi'(0)=0\). The difference equals
\[
 (e^{it(1-\theta)B}-I)X e^{it\theta\hat B}
 +X(e^{it\theta\hat B}-I).
\]
Each parenthesized difference, and its adjoint, maps RMS to sup with norm at most \(4K\) times the absolute value of its time argument. The mixed bound therefore gives
\[
 \|\phi(B)-\phi(\hat B)\|_{2,h\to 2,h}
 \le \frac{4K}{2\pi}\left(\int_{\mathbb R}t^2|\widehat\phi(t)|\,dt\right)\inf_{\gamma>0}\mathcal E'_\gamma.
\]
This result still requires the same full-vector observations at the fixed source and the excitation condition for the uniform linear rate.
