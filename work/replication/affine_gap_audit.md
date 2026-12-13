# Fixed affine rules already lose a power on homogeneous paths

Fix the insulated cell model, source, time \(T>0\), and scalar heat target in [fixed-path.md](../../outputs/Renewal/fixed-path.md). Restrict the faces to one common conductivity \(a\in[0.3,3]\). A record is the function
\[
 H_N(a)(s)=u^\top s(sI+A(a))^{-1}u,\qquad s>0.
\]
Allow one arbitrary fixed additive perturbation of sup norm at most \(\delta\). For all sufficiently small \(\delta\), **on every** \(N\in4\mathbb N\) with \(N\ge C_T\sqrt{\log(1/\delta)}\), each fixed affine rule on the record has worst absolute error at least
\[
 \delta^{3/5}.
\]
This includes randomized rules affine in the record for each seed, under worst expected absolute loss. The noise is chosen before the seed. The result also holds up to a constant for scalar reports from normalized solves with residual at most \(\delta\), since adding the unit constant vector times \(2e(s)\) realizes any scalar displacement \(|e(s)|\le\delta/2\).

The restriction to affine rules matters. In this homogeneous subclass, the first nonconstant mode alone gives \(|\partial_a H_N(a)(1/T)|\ge 4T/(1+3\pi^2 T)^2\). Inverting that monotone reading after clipping and then evaluating the heat gives \(O_T(\delta)\) error. The heat derivative is bounded by \(1/(0.3e)\).

## Cost of continuing an affine estimate

Write \(L=\log(1/\delta)\) and suppose the worst loss is at most \(\epsilon=\delta^{3/5}\). It suffices to use continuous perturbations on the compactified shift interval \([0,\infty]\). The mean estimate is affine, \(b+B(f)\), with \(\|B\|\le\epsilon/\delta\) on this real function space. Indeed, compare the two records \(H_N(a)\pm\delta g\) for every continuous \(\|g\|_\infty\le1\), take expectations, and divide their difference by \(2\delta\). This argument also proves integrability of the random linear parts on each such g and hence of the intercept. Jensen's inequality controls the mean bias. No exchange of an expected coefficient norm with a supremum is used. Evaluating once at a clean record gives \(|b|\le 1+\epsilon+\epsilon/\delta\).

Diagonalizing the uniform path in discrete cosines gives
\[
 \lambda_j=4TN^2\sin^2(\pi j/(2N)),\qquad
 w_0=1/4,\qquad w_j\lambda_j=8T\sin^2(\pi j/4)\quad(1\le j<N).
\]
Indeed the nonconstant normalized eigenvectors have entries \(\sqrt{2/N}\cos(\pi j(i-1/2)/N)\), whose first-quarter sums give these weights. Thus
\[
 P_N(a)=\sum_{j=0}^{N-1}w_j e^{-a\lambda_j},\qquad
 H_N(a)(s)=\sum_j w_j\frac{sT}{sT+a\lambda_j}.
\]
The weights sum to one. On every compact subset of the slit plane \(\mathbb C\setminus(-\infty,0]\), the latter record is bounded independently of N and analytic in sup norm. Each kernel is \((1+ta)^{-1}\) for some \(t\ge0\), uniformly bounded there with its derivatives. Consequently \(F_N(a)=b+B(H_N(a))\) using complex extension is analytic there with bound \(C\epsilon/\delta\).

## An explicit analytic change of parameter

Put \(R=1.965\), \(c=\sqrt{0.9}\), and
\[
 \phi(w)=4\sum_{n\ge1,\ n\ {\rm odd}}\frac{\cos(nw)}{n\sinh(nR)},\qquad
 a(w)=c\exp\phi(w),\qquad |\Im w|<R.
\]
For real w, \(|\phi(w)|\le\phi(0)<1.1512<\tfrac12\log10\), so the image is admissible.
On \(0<t<\pi,\ 0<y<R\), \(U(t,y)=-\Im\phi(t+iy)\) is the bounded harmonic function with boundary values \(\pi\) on top and zero on the other three sides. This follows from the sine series of the constant on \((0,\pi)\). For boundedness up to the corners, subtract the series with \(\sinh(ny)/\sinh(nR)\) replaced by \(e^{-n(R-y)}\). The difference converges uniformly and the replacement is the bounded imaginary part of \(4\operatorname{artanh}(e^{y-R+it})\). The maximum principle ignores the finitely many corners for bounded functions, as follows by adding arbitrarily small positive logarithmic barriers there. Thus \(0<U<\pi\), and symmetry gives a slit-plane image on the whole open strip.

The maximum in t occurs at \(\pi/2\). In fact for \(0<b<\pi/2\), \(U(2b-t,y)-U(t,y)>0\) on \(0<t<b\) by boundary comparison. Also \(U(t,y+h)-U(t,y)>0\) on the common rectangle by the same principle. Hence \(U_t>0\) on the open left half and \(U_y>0\) in the interior by harmonicity. Symmetry and the boundary point lemma for \(U_t\) give \(U_{tt}(\pi/2,y)<0\).

There is a unique \(r\) with \(U(\pi/2,r)=\pi/2\), and **\(r<3R/5\)**. At \(y=1.179=3R/5\) the decreasing alternating series through its sixth term gives
\[
 U(\pi/2,y)\ \ge\
 4\sum_{n=1,3,\ldots,11}(-1)^{(n-1)/2}
 \frac{\sinh(ny)}{n\sinh(nR)}>1.5709>\pi/2 .
\]
The terms decrease since \(x\coth x\) increases. For reproducible rational bounds in these two numerical inequalities, truncate \(\phi(0)\) after 11 and add \(10^{-8}\) for the geometric tail. Bound \(e^x\) for each positive argument by its degree-200 Taylor sum and that sum plus \((x^{200}/200!)x/(201-x)\), and take reciprocals for negative arguments. These give \(\phi(0)<1.15115\), \(e^{2.3024}<10\), and the six-term sum above \(>1.57093\).

The closed strip through height r has \(\Re a\ge0\). At \(w_*=-\pi/2+ir\) the Taylor expansion along the horizontal is
\[
 a(w_*+x)=ic+iD x+Q x^2+O(x^3),\qquad D>0,\quad \Re Q>0 .
\]
Here \(D=cU_y(\pi/2,r)\) by the Cauchy–Riemann equations and \(2\Re Q=-cU_{tt}(\pi/2,r)\).

## A forbidden block of Fourier coefficients

Let \(p(t)=P_N(a(t))\), \(f(t)=F_N(a(t))\), and use Fourier coefficient convention \(\widehat p_n=(2\pi)^{-1}\int p(t)e^{int}dt\) over a period. Put \(g(t)=p(t+ir)\), so \(|g|\le1\). For any \(R'<R\) above r, upward contour shifts and the real bias imply for \(n>0\)
\[
 |\widehat g_n|\le \epsilon e^{rn}
        +C_{R'}(\epsilon/\delta)e^{-(R'-r)n}.
\]
Choose \(R'\) close enough to R that \(r/R'<3/5\). At \(n=L/R'\) both exponential rates are strictly negative. Thus for some fixed \(\eta,b_0>0\),
\[
 |\widehat g_n|\le C e^{-b_0L}\qquad
 \text{whenever } |n-L/R'|\le\eta L.                       \tag{1}
\]

## Isolating one discrete mode contradicts (1)

Choose the first positive odd k with \(D\lambda_k\ge L/R'\). For \(N\ge C_T\sqrt L\) with a sufficiently large constant, \(k\le N/3\), \(k\asymp_T\sqrt L\), and \(n_0=D\lambda_k=L/R'+O_T(k)\). These facts follow from \(4Tj^2\le\lambda_j\le\pi^2Tj^2\) and \(\lambda'_j=2\pi TN\sin(\pi j/N)\) for the smooth interpolation. Put
\[
 q_k=\lambda_k/k^2,\qquad d_k=D\lambda'_k/k.
\]
Both stay in fixed positive compact intervals. For each such d choose \(\chi_d\) smooth of integral one, supported in a common compact subset of \((0,\infty)\), with uniformly bounded derivatives of every fixed order and
\(\int\chi_d(y)e^{-imdy}dy=0\) for every nonzero integer m. Convolve a fixed smooth probability density supported in \([1,2]\) with the uniform probability on \([0,2\pi/d]\).

Consider the complex integral
\[
 I_k=k^2e^{ic\lambda_k}\int
 \chi_{d_k}(y)e^{Qq_k y^2}
 g(-\pi/2+y/k)e^{in_0 y/k}\,dy .
\]
In its Fourier expansion the test at index n is bounded, before the \(k^2\) prefactor, by \(C_p(1+|n-n_0|/k)^{-p}\) for every fixed p by integration by parts. Inside (1) this gives an exponentially small contribution up to polynomial factors. Outside (1), \(|\widehat g_n|\le1\) and summation gives \(O_p(k^{4-p})\) including the prefactor. Thus \(I_k=o(1)\).

Instead expand the heat in its eigenmodes. Write \(E_k(y)=a(w_*+y/k)-ic-iDy/k\). The contribution of mode j equals
\[
 k^2w_j e^{ic(\lambda_k-\lambda_j)}
 \int\chi_{d_k}(y)\exp\{Qq_k y^2-\lambda_jE_k(y)\}
 e^{-iD(\lambda_j-\lambda_k)y/k}\,dy .
\]
For \(j=k+m\) with m fixed, the first exponent tends uniformly to zero and \(D(\lambda_j-\lambda_k)/k=m d_k+O_T(m^2/k)\). Thus each fixed nonzero neighbor vanishes by the chosen Fourier zeros. Mode k contributes \(4T/q_k+o(1)\), bounded away from zero.

To justify summation, on the common support \(\Re E_k\ge c_1/k^2\), and \(E_k\) and each fixed-order derivative are \(O(k^{-2})\). Therefore derivatives of the nonoscillatory integrand through order p are bounded uniformly in j and k by a constant times
\((1+\lambda_j/k^2)^p e^{-c_1\lambda_j/k^2}\). The sine difference identity gives
\[
 |\lambda_j-\lambda_k|=4TN^2\left|\sin\frac{\pi(j-k)}{2N}\right|
 \sin\frac{\pi(j+k)}{2N}\ \ge c_T |j-k|(j+k)
\]
since \(k\le N/3\). Integration by parts bounds the integral by \(C_p(1+|j-k|)^{-p}\). The modes \(j<k/2\) together cost \(O(k^{2-p})\) using \(\sum w_j=1\). For \(j\ge k/2\), \(k^2w_j\) is uniformly bounded, giving a summable majorant in m. Hence \(I_k=4T/q_k+o(1)\), a contradiction.

The analytic argument proves the power for every exponent strictly above \(r/R\). The small slack for \(3/5\) makes this an asymptotic information bound. It predicts no crossover tolerance or practical time ratio. The proof avoids an exchange of mesh and noise limits and does not require coherence of the entire heat spectrum on an imaginary-axis segment.
