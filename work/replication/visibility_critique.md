# Independent check of flux visibility and its Wronskian extension

**Verdict.** The argument in [hidden_flux.md](hidden_flux.md) passes under its stated hypotheses, including measurable conductivity and every positive grid size divisible by four. The same conclusion holds for a Wronskian anchored at any fixed positive shift. The proof supplies neither a practical shift count nor a floating-point accuracy guarantee. The raw two-cell determinant can be of order \(h^2\) even on a visible endpoint face.

## Checks on the original proof

Use the source of height one, \(b=1/4,\ \alpha=3/10,\ \beta=3,\ Q=20\), and the physical flux normalization of [the statement](hidden_flux.md#statement).

* **Cut traces.** If \(g_s(x)=0\), the two restrictions satisfy the separate Neumann problems with equal cut values. Uniqueness of the integral initial value problem for bounded measurable coefficients forces a nonzero endpoint value of each eigenfunction and a one-dimensional eigenspace. Off the poles, the bound on \((1+\lambda)/|s+\lambda|^2\) on compact \(s\)-sets gives convergence of the resolvent expansion in the form norm. Endpoint evaluation is continuous there. At a right eigenfrequency \(k\), the residue is \(\phi(x)^2 F(k)\) for the real normalized eigenfunction. Cancellations cannot remove a pole unless \(F(k)=0\). This count allows left eigenvalues to be invisible too.
* **Transfer growth.** One can take interval averages of \(1/a\) on successive dyadic partitions of \([x,b]\). They converge in \(L^1\) by continuous approximation and preserve the bounds. In the proposed coordinates \(Z=(y,\sqrt{H}p/k)\), the skew matrix multiplied by \(k\sqrt H\) has Hermitian part with eigenvalues \(\pm\sqrt H|\operatorname{Im}k|\). The error matrix has Euclidean operator norm at most \(\sqrt\beta |k||1/a-H|+Q/(\sqrt\alpha |k|)\). The norm ratio at a jump is bounded by \(\max(1,\sqrt{H_+/H_-})\). For a partition with \(J\) pieces the logarithmic cost is at most \((J-1)\log(\beta/\alpha)/2\), independent of \(k\). These bounds hold up to every intermediate integration point, so taking the integral costs at most a factor \(d\). The order of limits is essential. Fix the profile and partition for each \(\varepsilon\), send the radius to infinity, then send \(\varepsilon\) to zero. No uniform partition approximation of the full class is assumed.
* **Zero count.** For \(R>\sqrt Q\) the positive frequency counts obey
  \[
  N_R(R)\ge\left\lfloor(1-x)\sqrt{R^2-Q}/(\pi\sqrt\beta)\right\rfloor,\qquad
  N_L(R)\le 1+\left\lfloor xR/(\pi\sqrt\alpha)\right\rfloor .
  \]
  This allows a zero Neumann eigenvalue. The even entire function has \(F(0)\ge d>0\). Count both signs of every missing frequency. For Jensen's formula one can take radii off the zero set, and endpoint counting conventions have no effect on the integral. The lower coefficient of \(R\) is \(2((1-x)/\sqrt\beta-x/\sqrt\alpha)/\pi\), with an \(O(\log R)\) integrated error. The upper coefficient is \(2d/(\pi\sqrt\alpha)+\varepsilon\). Replacing the left count by any finite pole count at \(x=0\) forces \(1\le\sqrt{10}/4\), impossible.
* **Numerical margins.** The resulting bound \(d\le(\sqrt{10}-3)/4<1/24\) follows from \(10< (19/6)^2\). The right Green function is positive and nonincreasing, with endpoint flux \(-1\) and zero far-end flux. Its diagonal is bounded using the energy variational formula, which does not require a pointwise ordering of off-diagonal kernels. At \(s=20\) the argument of the cotangent is at least \((3/4)\sqrt{20/0.3}=\sqrt{37.5}>6\), and \(\coth 6<6/5\). Thus \(d\,\coth((1-x)\sqrt{s/\alpha})/\sqrt{\alpha s}<1/(20\sqrt6)<1/40\).
* **Refinement.** Weak-star subsequences exist sequentially on bounded sets because \(L^1(0,1)\) is separable. The integral flux equations give uniform Lipschitz bounds at each fixed shift. For instance \(|g'_s|\le1+Q/s\) and \(|v'_s|\le(1+Q/s)/\alpha\). These bounds apply to the respective linear interpolants. On the outer half-cells the derivative of the value interpolant vanishes and the interpolated flux is \(O(h)\). Thus the center-to-center flux samples extended by zero there give a uniform \(O(h)\) error. At collapsing cuts, divide the exact flux integral or cell sum by its own length before passing to the limit. Dividing an unspecified uniform convergence error by the distance to the boundary would be invalid. At zero, the averages of \(q\) on these cuts supply a single subsequential \(q_*\) for all shifts. At one, strict positivity of the limiting endpoint value suffices. Analyticity of each flux follows from the resolvent and its integrated first-order equation.
* **Fixed meshes.** Irreducibility and the discrete minimum principle give strictly positive values. A zero flux at face \(i\) equates the two adjacent values and cuts the matrix into Neumann blocks. With \(M=N/4\) and \(1\le i<M\), the normalized right eigenvector starts with \(1\), and the coefficient of \(\lambda^{j-1}\) in its \(j\)-th component is \((-h^2)^{j-1}/\prod_{\ell=1}^{j-1}a_{i+\ell}\). Thus the forced sum has degree \(M-i-1\), even if it consists only of the constant \(1\). Counting all eigenvalues, including zero, would require \(N-i\le i+M-i-1=M-1\), impossible. At \(N=4\) every interior face is at or beyond the source edge. At \(N=8\) the only earlier face has forced sum \(1\). Finite-dimensional compactness, with a constant face on a subsequence, covers every bounded set of grid sizes.

## A Wronskian with one fixed shift

Fix \(r>0\). For any sequence of distinct positive \(s_j\) accumulating inside \((0,\infty)\), there are \(m<\infty\) and \(c>0\) such that
\[
 \max_{j\le m}|W_{r,s_j}(x)|\ge c\,x(1-x),\qquad
 W_{r,s}=v_r g_s-v_s g_r .
\]
The same \(m,c\) work for the continuum and all the stated grids. They can also be chosen uniformly for \(r\) in any fixed compact subinterval of \((0,\infty)\). On a grid use the value on either side of each face in \(W\). This is the conductivity-weighted Wronskian. A source multiplied by two multiplies \(W\) by four.

**Interior of the continuum.** Cancellation of the two derivative products and the common killing term yields
\[
 W'_{r,s}=(s-r)v_rv_s+f(v_s-v_r),\qquad W_{r,s}(0)=W_{r,s}(1)=0 .
\]
On \([b,1)\), integration from 1 gives a strict sign for \(s\ne r\). At a fixed \(0<x<b\) it suffices to prove
\[
 \lim_{s\to\infty}g_s(x)/v_s(x)=0 .
\]
Indeed, if all Wronskians vanish, analyticity extends this to all positive \(s\), so every ratio equals \(g_r(x)/v_r(x)\). The limit forces a common zero of the fluxes, already excluded.

For the limit, solve \(-(a z')'+(s+q)z=0\) on \([0,b]\) with zero flux at 0 and \(z(b)=1\). The solution is positive and increasing by the positive Volterra iteration started with value 1 and flux zero at 0, then normalized at \(b\). Restarting at \(t\le x\) with nonnegative flux gives, for \(u\ge t\),
\[
 z(u)\ge z(t)+(s/\beta)\int_t^u (u-w)z(w)\,dw.
\]
Iteration gives \(1=z(b)\ge z(t)\cosh((b-t)\sqrt{s/\beta})\). On \([0,b]\), the mixed-boundary comparison principle gives
\[
 (1-z)/(s+Q)\le v_s\le 1/s .
\]
The lower comparison function has source \((s+q)/(s+Q)\le1\) and vanishes at \(b\). Hence \(v_s=1/s+O_x(s^{-2})\) uniformly on \([0,x]\), and \(\|g_s'\|_{L^\infty(0,x)}=O_x(s^{-1})\). For \(L=s^{-1/2}<x\),
\[
 \frac{L}{\beta}|g_s(x)|
 \le |v_s(x)-v_s(x-L)|+\frac{L^2}{2\alpha}\|g_s'\|_{L^\infty(0,x)} .
\]
Thus \(g_s(x)=O_x(s^{-3/2})\), proving the limit. This argument need not be uniform as \(x\to b\).

**Discrete interior.** Write \(v_{s,i}\) for the cell values and \(g_{s,i}\) for the face fluxes. The equality \(v_{s,i+1}-v_{s,i}=h g_{s,i}/a_i\) shows that replacing both left values by both right values leaves \(W_i\) unchanged. Therefore
\[
 W_i-W_{i-1}=h\big[(s-r)v_{r,i}v_{s,i}+f_i(v_{s,i}-v_{r,i})\big],\quad W_0=W_N=0 .
\]
Summing from the right excludes a common zero for \(i\ge M\). At \(i<M\) both adjacent cells are forced. The fixed-matrix expansion \(v_s=f/s+O_N(s^{-2})\) gives \(g_{s,i}/v_{s,i}\to0\). A common Wronskian zero again implies a common flux zero. This expansion is used only at fixed \(N\).

**Uniformity including endpoint layers.** If no finite prefix works, take a sequence with the first \(j\) normalized Wronskians all tending to zero. Extract the coefficients, cuts and solutions as in the flux proof, including the anchor. If the anchor varies on a compact interval, extract \(r_j\to r\) and pass to the limit in its own equations. At an interior limit cut, every chosen Wronskian vanishes. The preceding argument rules this out in the continuum or on a fixed mesh. At cuts tending to one, divide the right integral or sum by \(1-x\). Its limit for \(W/(1-x)\) is \(-(s-r)v_r(1)v_s(1)\ne0\) for any chosen \(s\ne r\). At cuts tending to zero, divide the left integral or sum by \(x\). Uniform convergence of the values, including cell-constant values, gives
\[
 0=(s-r)v_r(0)v_s(0)+v_s(0)-v_r(0).
\]
Consequently \(v_s(0)=1/(s+q_*)\) with \(q_*=1/v_r(0)-r\ge0\) for every selected \(s\), hence for all positive \(s\). This contradicts the endpoint pole count. No boundary value of \(q\) is needed in the Wronskian argument.

## What the bound controls

The flux-free primitive above determines \(W_i\) using only observed values. The adjacent-cell determinant is
\[
 D_i=v_{r,i}v_{s,i+1}-v_{s,i}v_{r,i+1}
     = hW_i/a_i .
\]
In exact arithmetic \(a_i=hW_i/D_i\) for a visible shift. One can choose a maximizer of \(|W_i|\) from the primitive. For a fixed finite family the primitive from the nearer endpoint gives an upper bound \(C\min(x_i,1-x_i)\), hence the largest \(|D_i|\) is of order \(h^2\) at either extreme face. Entrywise absolute perturbations of size \(\delta\) can change \(D_i\) by order \(\delta\) there. In particular, varying one neighboring entry changes the determinant by that variation times a positive anchor value, bounded away from zero under refinement by compactness. This is a limitation of direct determinant inversion. A claim about the stability of the scalar heat observable under bounded equation residuals needs its own estimate.
