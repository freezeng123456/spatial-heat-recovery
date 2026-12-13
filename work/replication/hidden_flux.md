# A continuum of shifts exposes every interior face

**Working brief.** Can the [two-shift obstruction](killing_path.md) persist for every positive shift at one interior point? No, for the left-quarter source on a unit Neumann path with measurable \(0.3\le a\le3\) and \(0\le q\le20\). A count of the right-hand eigenvalues forces a hypothetical split so close to the source edge that the two boundary values differ at shift 20. The count uses an entire function on the short forced portion and requires no variation bound. Compactness then supplies finitely many fixed shifts with a uniform lower bound on their largest absolute flux, scaled by the distance to the endpoints. This includes the equal-cell discretizations. The number of shifts and stability constant are nonconstructive. The argument concerns flux. Recovery of unknown killing from the same data would need a separate argument.

## Statement

Put \(b=1/4,\ \alpha=3/10,\ \beta=3,\ Q=20\). Divide out the factor 2 in the source. Write
\[
 f=\mathbf 1_{[0,b]},\quad Aw=-(a w')' + qw,\qquad
 v_s=(s+A)^{-1} f,\quad g_s=a v_s',\quad s>0.
\]
Here \(A\) is the Neumann operator defined by the form on \(H^1(0,1)\). The flux has a continuous representative since \(g_s'=(s+q)v_s-f\). Both endpoint fluxes are zero.

For **every** interior \(x\) there is a positive \(s\) with \(g_s(x)\ne0\). In fact, given any distinct positive shifts \(s_i\) with an accumulation point in \((0,\infty)\), there are \(m<\infty\) and \(c>0\) independent of the coefficients such that
\[
 \max_{i\le m}|g_{s_i}(x)|\ge c\, x(1-x).
 \tag{1}
\]
This holds simultaneously on the continuous interval and on the grids specified below. Multiplying the source by 2 multiplies the flux by 2.

## Why a common zero forces many invisible eigenvalues

The solution is strictly positive. In fact testing its negative part gives nonnegativity. A zero at a minimum has zero flux by continuity of the flux and uniform ellipticity, also at a Neumann endpoint. The integral equations \(v'=g/a,\ g'=(s+q)v-f\) then give a negative value next to that zero in the forced region, or propagate zero through the unforced region up to the source edge and give the same contradiction. Thus for \(b\le x<1\) we have
\[
 g_s(x)=-\int_x^1(s+q)v_s<0.
\]
Suppose \(0<x<b\) is a common zero. Cutting at \(x\) gives two independent Neumann problems. Their traces at the cut agree for all \(s>0\). The left problem has constant forcing 1. The right problem has forcing 1 on an interval of length \(d=b-x\) adjoining the cut and zero farther out.

On each side the boundary trace is meromorphic in \(s\). Indeed the regular Neumann problem has compact resolvent by the compact embedding of \(H^1\) into \(L^2\), and each eigenfunction is determined by its value and zero flux at the cut. This gives simple eigenvalues and a nonzero endpoint value. For an \(L^2\)-normalized eigenfunction \(\phi\) with eigenvalue \(\lambda\), the residue at \(-\lambda\) is \(\phi(x)\int f\phi\) on that side. The evaluation is legitimate in \(H^1\), since off the pole the spectral expansion of the resolvent applied to \(f\) converges locally uniformly in the form norm. Equality on the positive axis gives equality as meromorphic functions.

Define \(y(t,k)\) on the right by
\[
 y'=p/a,\qquad p'=(q-k^2)y,\qquad y(x,k)=1,\quad p(x,k)=0,
 \qquad F(k)=\int_x^b y(t,k)\,dt.
\]
The integral equation and its convergent iterates make \(F\) even and entire. At \(k=0\), \(y\ge1\) by positivity of the iterates, so \(F(0)>0\). For **each** positive right eigenfrequency \(k=\sqrt\lambda\), either \(k\) is also a left eigenfrequency, or \(F(k)=0\), since otherwise the right residue is nonzero.

Write \(N_R(r),N_L(r)\) for the numbers of positive eigenfrequencies through \(r\) on each interval. Comparison of forms with the constant Neumann problems via the min-max principle gives
\[
 N_R(r)\ge\frac{1-x}{\pi\sqrt\beta}r-O(1),\qquad
 N_L(r)\le\frac{x}{\pi\sqrt\alpha}r+O(1).
\]
For example, the right eigenvalue with index \(j\ge0\) is at most \(Q+\beta(j\pi/(1-x))^2\). Counting both signs, the number \(n_F(r)\) of complex zeros in the disk of radius \(r\), with multiplicity, is at least \(2(N_R(r)-N_L(r))\).

## The count with measurable conductivity

For all \(\varepsilon>0\) and \(|k|\ge1\),
\[
 \log |F(k)|\le C_\varepsilon+\frac{d}{\sqrt\alpha}|\operatorname{Im} k|+\varepsilon |k|.
 \tag{2}
\]
The constant may depend on the particular coefficients. To see this, approximate \(h=1/a\) on \([x,b]\) by a finite interval step function \(H\in[1/\beta,1/\alpha]\) in \(L^1\). Within each interval set \(Z=(y,\sqrt H p/k)^T\). Then
\[
 Z'=k\sqrt H
 \begin{pmatrix}0&1\\-1&0\end{pmatrix} Z
 +\begin{pmatrix}0& k(h-H)/\sqrt H\\ \sqrt H q/k&0\end{pmatrix} Z.
\]
The Hermitian part of the first matrix has largest eigenvalue \(\sqrt H|\operatorname{Im}k|\). The second matrix has norm at most \(\sqrt\beta |k||h-H|+Q/(\sqrt\alpha|k|)\). Integrate the resulting log-norm inequality through the intervals. The reweightings of the second component at their boundaries cost only a finite factor independent of \(k\). Choosing \(\sqrt\beta\|h-H\|_1\le\varepsilon\) gives (2) on integration of \(y\). No uniform control of the number of intervals or jumps is needed.

By Jensen's formula and the angular mean \(2/\pi\) of \(|\sin\theta|\),
\[
 \int_0^r\frac{n_F(t)}t\,dt\le
 C'_\varepsilon+\left(\frac{2d}{\pi\sqrt\alpha}+\varepsilon\right)r .
\]
Integrating the lower count from 1 to \(r\), dividing by \(r\), then sending \(r\to\infty\) and \(\varepsilon\downarrow0\), forces
\[
 \frac{1-x}{\sqrt\beta}\le\frac{x+d}{\sqrt\alpha}=\frac b{\sqrt\alpha}.
 \tag{3}
\]
In particular \(x\ge1-\sqrt{10}/4\), hence \(d\le(\sqrt{10}-3)/4<1/24\).

## One shift excludes the remaining cuts

At \(s=20\) the left value is at least \(1/(s+Q)=1/40\) by the constant subsolution. The right trace satisfies
\[
 v_s(x)\le d\,\frac{\coth((1-x)\sqrt{s/\alpha})}{\sqrt{\alpha s}}.
 \tag{4}
\]
Indeed let \(G\) represent endpoint evaluation at \(x\) in the energy inner product \(E_s(w,z)=\int_x^1 aw'z'+(s+q)wz\). Then \(G\ge0\) by testing its negative part and \(aG'(t)=-\int_t^1(s+q)G\le0\) in the interior. Thus \(v_s(x)=\int_x^b G\le dG(x)\). The variational identity \(G(x)=\sup_{w\ne0}w(x)^2/E_s(w,w)\) gives the upper bound by replacing \(a,q\) with \(\alpha,0\). The constant-coefficient representer is \(\cosh((1-t)\sqrt{s/\alpha})/[\sqrt{\alpha s}\sinh((1-x)\sqrt{s/\alpha})]\), yielding (4). Its hyperbolic cotangent factor is less than \(6/5\) since the argument exceeds 6. Thus the right trace is below \(1/(20\sqrt6)<1/40\), a contradiction.

We will also need the limiting case \(x=0\). The full problem's left endpoint trace cannot have only finitely many poles, so in particular it cannot be \(1/(s+q_*)\) for every positive \(s\) and a fixed \(q_*\ge0\). Indeed the identical count with \(N_L(r)\) replaced by the number of poles and \(d=b\) would force (3) at \(x=0\), which is false.

## Uniformity and refinement

For a sequence of profiles, pass to weak-star limits of \(1/a\) and \(q\) in \(L^\infty\). The limits obey the same bounds with \(a\) defined by taking the reciprocal after passing to the limit. For each fixed \(s>0\), \(0\le v_s\le1/s\), and both \(g_s\) and \(v_s\) have uniform Lipschitz bounds by the first-order equations and the endpoint conditions. On a subsequence they converge uniformly. Integrating the first-order equations, weak-star convergence times uniform convergence identifies the solution and flux for the limiting coefficients. Take one subsequence for the countably many shifts.

If (1) fails, take a sequence of profiles and interior cuts \(x_j\) where the maximum for the first \(j\) shifts, divided by \(x_j(1-x_j)\), tends to zero. Extract \(x_j\to x\). In the interior all the limiting fluxes at \(x\) vanish. Analyticity in \(s\) gives vanishing for every positive shift, already excluded. At \(x=1\), the integral from \(x_j\) to 1 gives \(-g_s(x_j)/(1-x_j)\ge s\min_{[x_j,1]}v_s\), bounded away from zero along the sequence for even one fixed shift by uniform convergence and strict positivity of the limit. At \(x=0\), take a further subsequence on which the averages of \(q_j\) over \([0,x_j]\) tend to \(q_*\). Integrating the flux from zero gives the limit \((s+q_*)v_s(0)-1=0\) for every selected shift. Analyticity gives the impossible one-pole trace above. This proves (1).

For the discrete version take \(N\) a multiple of 4, \(h=1/N\), cell values \(v_i\) with unit forcing on the first \(N/4\) cells, and
\[
 g_i-g_{i-1}=h((s+q_i)v_i-f_i),\qquad
 v_{i+1}-v_i=h g_i/a_i,\qquad g_0=g_N=0.
\]
Evaluate (1) at \(x=i/N\) for the flux \(g_i\) in this physical normalization. For \(N\to\infty\), linearly interpolate the flux at faces and the values at centers, extending the values constantly to the endpoints. The discrete maximum principle gives the same bounds on \(v_i\), and the recurrences give the same uniform Lipschitz estimates. The cell-constant values differ from the interpolant by \(O(h)\), as do the samples of the flux held between centers. Take \(q\) cellwise constant and \(1/a\) constant between centers, extended by any admissible values in the two end half-cells. The integrated equations then pass to the same limit, with endpoint averages taken over full cells. This rules out a violating sequence with unbounded grid sizes after extraction.

At any bounded grid size a violating sequence would give an exact common zero by finite-dimensional compactness and analyticity. At or beyond the last forced cell the negative flux formula excludes one. For a cut after \(i<N/4\) cells, the right block has \(N-i\) simple eigenvalues with nonzero endpoint eigenvector components. The left block supplies at most \(i\) poles. Normalizing the right eigenvector's first entry to 1 generates its \(j\)-th entry as a degree \(j-1\) polynomial in the eigenvalue by the tridiagonal recurrence, with nonzero leading coefficient. The sum on the \(N/4-i\) forced cells has degree \(N/4-i-1\), ruling out more than that many invisible right eigenvalues. This would require \(N-i\le N/4-1\), impossible. Thus (1) holds on the entire grid family.
