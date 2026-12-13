# Independent audit of the fixed-record randomized lower bound

I found no gap in the leading count constant \(1/2\) in [the randomized argument](path_shift_random.md), assuming (5) and (12) of [the deterministic proof](path_shift_count.md). The claim is minimax over meshes with uniformly bounded scalar error. In fact a single mesh with \(N=O(\delta^{-1})\) cells suffices for this prior. This is a sufficient size, with no claim of necessity. The argument gives no lower bound for exact readings, full states, or a solver forced to produce one specific pattern of residuals.

## Exact family and scale

The ordered-integral inverse near zero works on continuous functions. Integrating out the last ordered variable gives operator norm at most \(d^{j-1}/(j-1)!\) for the degree-j multilinear term. Moving boundaries have measure zero except the second term's lower endpoint, where one uses the one-sided limit. The linear part is the identity, giving a real local inverse. The coefficient of k in (3) of the deterministic proof is both \(-2\int t\beta\) and \(e^{-h(0)}(\int\rho-d)\), by integrating \((\rho v')'=k^2\rho v\). For the even, mean-zero f, both the length correction and the denominator correction vanish. Substitution \(2t=1+y\) leaves the factor \(2/k\) in the reading kernel. Inverting its second derivative divided by s yields the factor \(1/(2\sqrt{\pi aT})\) per translated Gaussian in (3) of the randomized proof. The lowest cosine frequency \(1/(4aT)\) occurs once. The series normalized on the imaginary axis is periodic and nonzero.

The weighted polynomial cutoff \(D=\lceil8L\rceil\) puts \((1+\sqrt n W_*)2^{-D}=o(\delta W_*)\). Removing the weighted constant leaves exactly the residual vector in (4). The smaller central interval has weight bounded below. The Taylor error for degree \(m=\lceil8L/\ell\rceil\) at radius \(B\ell+O(1)\) has log at most \(-4L+O(L\log\ell/\ell)\). The Cauchy circle fits the strip of (12). Each cosh costs two rates. With \(d_0=\log\ell\), the logarithm of the amplified error is bounded by
\[
  -\frac{(C_1-\log C')L}{d_0+C_1}
  +O(Ld_0/\ell+\ell^2).
\]
This tends to minus infinity for fixed \(C_1>\log C'\). Meanwhile \((1+\sqrt n) W_*\) has log \((C_0+1)\ell^2+O(\ell)\), strictly below the selected vertical growth. Thus (4) holds uniformly, even for coalescing, repeated or unbounded shifts.

## A quantitative common mesh

The original compactness argument suffices. Here is a direct rate for the same face sampling. On the retained cube the bound on \(\|f\|_\infty\) is \(O(L^{-3/2})\). The inverse gives uniformly bounded q, so \(a_{\rm phys}=a\rho^2\) has derivative \(-4a\rho q\) on the right and joins continuously to the left. Hence \(b=1/a_{\rm phys}\) is uniformly Lipschitz.

Let \(h_N=1/N\), \(r=1/4\), and \(v=s(sI+A)^{-1}u\) in physical coordinates. The flux \(F=-a_{\rm phys} v'/s\) satisfies \(F'=u-v\), zero endpoint values, and
\[
 -F''+s bF=2\delta_r,\qquad H(s)=1-2F(r).
\]
The sampled mesh gives \(F_i=h_N\sum_{j\le i}(u_j^{\rm phys}-v_j^{\rm phys})\). Subtracting adjacent equations gives
\[
 (2F_i-F_{i-1}-F_{i+1})/h_N+s h_N b(ih_N)F_i=2\mathbf1_{i=Nr}.
\]
Thus the piecewise linear \(F_N\) solves the same weak equation on grid functions with trapezoidal quadrature \(Q_N\) in the mass term, and \(H_N=1-2F_N(r)\).

For \(|\arg s|\le2\pi/3\) set \(K=1+\sqrt{|s|}\) and \(\|g\|_s^2=\|g'\|_2^2+|s|\|g\|_2^2\). On \(H^1_0\), Poincaré and \(\|g\|_\infty^2\le2\|g\|_2\|g'\|_2\) give \(\|g\|_2\le C K^{-1}\|g\|_s\) and \(\|g\|_\infty\le C K^{-1/2}\|g\|_s\). Rotation by \(-\arg(s)/2\) gives uniform coercivity for both forms since \(Q_N(|g|^2)\ge\int |g|^2\) for piecewise linear g. Hence \(\|F\|_s\le C K^{-1/2}\).

For nodal interpolation \(I_N\), \(\int (I_NF-F)'\overline{g'}=0\) for grid tests g. The remaining consistency error before multiplication by s is bounded by
\[
 \left|Q_N(bF\bar g)-\int bF\bar g\right|
 \le h_N\|(bF\bar g)'\|_1
 \le C h_N K^{-1}\|F\|_s\|g\|_s .
\]
Test with \(I_NF-F_N\) and use point evaluation at the node r. This yields
\[
 |H_N(s)-H(s)|\le C h_N |s|/K^2.
\]
Sector inversion of the difference divided by s gives \(|P_N-P|\le C_T h_N\) by absolute integration on the radius-one arc and the rays at \(\pm2\pi/3\). Choosing one multiple of four above \(C'/\delta\), with fixed \(C'\) large enough, gives both \(\delta/8\) budgets simultaneously.

The same rate extends to arbitrary bounded elliptic fields if face values can be chosen for the lower bound. With interior hat functions \(\psi_i\), set \(a_i^{-1}=h_N^{-1}\int b\psi_i\), a convex average. The quadrature error then becomes \(\int b[I_N(F\bar g)-F\bar g]\), of modulus at most \(h_N\|b\|_\infty\|(F\bar g)'\|_1\). This removes the Lipschitz assumption and also gives a common mesh for [two-layer witnesses](two_layer.md) at any prescribed positive slack.

## Fixed record, conditional law and loss

The countable clipped noise array and the retained coefficient vector define a Borel record before the seed. Uniform discrepancy is at most \(\delta(1/8+1/8+1/2)\) by mesh error, rounding and clipping. A fresh bin index is predictable from the seed and past data. Conditional on these and Z its unused noise is standard normal. Induction gives precision \(I+\delta^{-2}\sum R_k^\top R_k\) over distinct bins for the **unclipped** experiment. Stopping and the return flag are determined by the transcript and seed. Conditioning additionally on successful coupling would invalidate the Gaussian argument, and the proof avoids this. A dummy return for histories incompatible with the prior preserves runs generated by this prior. It need not preserve every legal off-prior run.

Only the visited auxiliary bins enter the coupling failure bound. The resulting small-ball ratio is \(O(\exp(5\ell-\ell^2/2))\), including the mesh allowance. Markov's inequality adds \(e^{-\ell^2/2}\) for the larger loss threshold. Averaging over the legal prior therefore forces a worst expected count at least \(n_0(1-O(e^{-c\ell^2}))\), with rounding and this loss absorbed in the bounded denominator correction. Fixed-cap success at any fixed positive probability also requires the leading constant. With expected count and success probability p alone this reasoning yields the smaller factor \(p-o(1)\). Deliberate early failure precludes a general upgrade.

## Extension to residuals preserving total mass

Suppose the scalar oracle returns \(u^\top z_s\) with \(r_s=(I+A/s)z_s-u\), \(\|r_s\|_2\le\delta\) and \(\mathbf1^\top r_s=0\). The residual function can depend on the field and shift and must be fixed before the seed. The leading count lower bound still holds.

Write \(e=N^{-1/2}\mathbf1\), \(c=u-e/2\), and \(\omega(s)=s/(1+s)\). Testing \((I+A/s)^{-1}\) by the unit cosine \(q_j=\sqrt{2/N}\cos(\pi(j-1/2)/N)\) gives
\[
 H(s)-1/4=c^\top(I+A/s)^{-1}c
 \ge \frac{(q^\top c)^2}{q^\top(I+A/s)q}
 \ge \frac{4}{\pi^2}\frac{s}{s+a_+\pi^2}\ge c_*\,\omega(s).
\]
Indeed \(q^\top c=1/[N\sin(\pi/(2N))]\) and \(q^\top A q\le a_+\pi^2\). Any scalar displacement \(|d_s|\le c_*\delta\omega(s)\) is realized by \(r_s=c\,d_s/(H(s)-1/4)\). This residual has zero sum and norm at most \(\delta\).

Repeat the fixed-record proof at noise \(\delta'=c_*\delta\) for the normalized reading \(\widetilde H=(H-1/4)/\omega\), keeping the heat target unchanged. The reading kernel can be taken as \((G_s(z)-G_s(0))/\omega\) since \(\int f=0\). The centered numerator is \(O(s)\) on the larger disk at zero shift. Its second derivative on the imaginary axis is also uniformly \(O(s)\) there. Hence the two uniform bounds and exponential mode count used in (4) still apply, with the constant absorbed in the polynomial. The mesh transfer above gives \(O(h_N)\) after division by \(\omega\). For rounding, \(\widetilde H\) is an integral of \((1+s)/(s+\lambda)\) over the positive spectrum. The absolute log-shift derivative is at most \((1+1/\lambda)/4\) per mode, and \(\lambda\ge4a_-\) by comparison to the constant field. Narrowing the log bins by a fixed factor therefore suffices. Replacing \(\delta\) by \(\delta'\) changes L by a constant and one can enlarge \(C_0\) by one to cover the original tolerance. Undo the normalization to obtain the required fixed scalar record. The proof allows a different residual at each shift. It makes no claim for one shared residual vector across all shifts.

A [separate proof for a shared residual](path_shared_residual.md) gives a strictly smaller sufficient count in that model.
