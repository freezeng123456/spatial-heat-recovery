# A uniform scalar Lipschitz bound fails even with every positive shift

Use the [fixed-interval model](fixed-path.md), the same normalized left-quarter indicator and any fixed T greater than zero. Allow \(a_-\!<a_+\), both positive and finite. Write \(H_a(s)=u^\top s(sI+A)^{-1}u\) and \(P(a)=u^\top e^{-TA}u\). Then
\[
 \sup_{N,\ a,\tilde a}
 \frac{|P(a)-P(\tilde a)|}{\sup_{s>0}|H_a(s)-H_{\tilde a}(s)|}=\infty .       \tag{1}
\]
This remains true for arbitrarily small perturbations of a constant field, with the perturbations confined strictly inside the source interval. Consequently a mesh-independent error proportional to the per-reading error is impossible for the scalar record. The [one-vector bound](fixed-path.md) is proportional to that error. Both statements concern the **same scalar output**.

## Sensitivity at a homogeneous field

Take \(a\in(a_-,a_+)\) constant, \(r=1/4\), and face \(x=i/N\in(0,r)\). Let
\[
 \kappa_N(s)=2N\operatorname{arsinh}\sqrt{s/(4aN^2)},\qquad
 d(k)=\left(\frac{\sinh((1-r)k)}{\sinh k}\right)^2 .
\]
Then the scaled sensitivity equals
\[
 G_{N,s}(x)=N\partial_{a_i}H_a(s)
 =-\frac{4}{a(1+s/(4aN^2))}\sinh^2(x\kappa_N(s))d(\kappa_N(s)).
\]
Indeed the difference of the normalized resolvent vector solves the Dirichlet tridiagonal system with right side \(sDu\). The entry of the inverse from source face \(rN\) to i is \(\sinh(i\kappa_N/N)\sinh((1-r)\kappa_N)/(aN^2\sinh(\kappa_N/N)\sinh\kappa_N)\). Differentiate the symmetric resolvent, contributing \(-N^3/s\) times the squared difference after the N scaling.

For \(x_N=i_N/N\to x\in(0,r)\), the sensitivities converge uniformly on the compactified positive line to
\[
 G_s(x)=-\frac4a\sinh^2(x\sqrt{s/a})d(\sqrt{s/a}),
\]
with zero endpoint values. On compact s intervals use the power series at zero and ordinary convergence elsewhere. The large-s tails are bounded by \(C\exp(-c\kappa_N)\), uniformly when the locations stay away from r. Here \(N\operatorname{arsinh}(w/N)\) increases with N for \(w>0\), so the uniform tail vanishes.

The heat sensitivities \(N\partial_{a_i}P\) likewise converge to \(G_T^{\rm heat}(x)\), the inverse Laplace transform at T of \(G_s(x)/s\). To verify this, invert on a radius-one arc and rays of angles \(\pm2\pi/3\). On this contour \(|1+s/(4aN^2)|\ge1/2\) and
\[
 \Re\kappa_N\ge 2N\operatorname{arsinh}\!\left(\Re\sqrt{s/(4aN^2)}\right)\ge c_a>0.
\]
The first inequality follows by taking real parts in the sinh equation. Hence the product of the hyperbolic factors is uniformly bounded using \(|\sinh z|\ge\sinh(\Re z)\) for positive real part and \(|\sinh z|\le\cosh(\Re z)\). The exponential in the inverse integral dominates both rays. The finite-dimensional inversion also follows by residues. Differentiation here is justified at each fixed N by the finite spectral theorem, or by analyticity of the matrix exponential and resolvent.

## Consequence of a hypothetical uniform estimate

If (1) failed with constant C, differentiation in every real direction on the interior faces would give the same bound between their linearized functionals at the homogeneous field. The difference quotients for the scalar record converge uniformly for each fixed N. For example the constant mode is independent of a and the other eigenvalues stay bounded away from zero in a neighborhood of that field. By linear extension and the representation of continuous functionals on \(C([0,\infty])\), there would be a signed measure \(\nu_N\) of total variation at most C satisfying
\[
 N\partial_{a_i}P=\int G_{N,s}(i/N)\,d\nu_N(s)
\]
on all the chosen faces simultaneously. The same reasoning works if the faces are restricted to any fixed nonempty open subinterval with closure in \((0,r)\). Along a weak-* convergent subsequence the uniform limits above imply
\[
 G_T^{\rm heat}(x)=\int G_s(x)\,d\nu(s)                    \tag{2}
\]
on that subinterval. The right side extends analytically to \(|\Re x|<r\) and has **bounded derivative on the imaginary axis**, because \(\sqrt{s/a}\,d(\sqrt{s/a})\) is uniformly bounded there as a function of positive real s. The endpoint contributions vanish.

## The heat sensitivity has unbounded derivative there

For \(\Re k>0\) write \(d(k)=\sum_b c_b e^{-2bk}\) using the three terms with b equal to \(j+r,\ j+1,\ j+2-r\) and respective coefficients \((j+1)(1,-2,1)\), \(j\ge0\). Expansion of the geometric-square denominator gives this identity. Therefore
\[
 G_T^{\rm heat}(x)= -\frac1a\sum_b c_b
 \left[\operatorname{erfc}\!\left(\frac{b-x}{\sqrt{aT}}\right)
 +\operatorname{erfc}\!\left(\frac{b+x}{\sqrt{aT}}\right)
 -2\operatorname{erfc}\!\left(\frac b{\sqrt{aT}}\right)\right].
\]
For real \(0<x<r\) this follows by termwise inversion on the same contour and the Laplace transform of the complementary error function, obtained by differentiation in b and the Gaussian integral. The series and its derivatives converge uniformly on compact subsets of the complex x-plane by Gaussian decay. At \(x=iy\) its derivative is a nonzero constant times
\[
 i e^{y^2/(aT)}\sum_b c_b e^{-b^2/(aT)}\sin(2by/(aT)).
\]
The sum is periodic since all b are multiples of \(1/4\). It is not identically zero because its lowest frequency has a nonzero coefficient. On a sequence separated by the period the derivative is therefore unbounded. Analytic continuation contradicts (2).

## Noise interpretation

The contradiction produces pairs at arbitrarily small separation by taking smaller and smaller perturbations at the selected meshes. Give the midpoint scalar record for both and set \(\delta\) to half the sup discrepancy. Even randomized procedures have worst expected absolute loss at least half the heat gap. The separation persists if the scalar instrument returns the inner product of an approximate vector solve with u and is only required to have normalized Euclidean residual at most \(\delta\). A desired scalar displacement of magnitude \(\delta/2\) or less can be produced by changing the normalized solution along the unit constant vector. That vector is in the kernel of A and has inner product \(1/2\) with u. A factor of two in the allowed noise does not change the obstruction.

The coefficients here stay in the same bounded elliptic interval on every mesh. In fact the supremum of the scalar minimax error over meshes divided by \(\delta\) tends to infinity. For any prescribed factor M, fix one mesh and one perturbation direction whose heat derivative exceeds \(4M d\) in modulus, where \(d>0\) is the sup norm of the record derivative. A zero record derivative would have zero heat derivative by Laplace uniqueness. Take a perturbation of size \(\delta/d\) on that fixed mesh for all sufficiently small \(\delta\). The record gap is at most \(2\delta\) while half the heat gap exceeds \(M\delta\). This argument does not quantify the divergence. The independent [sparse-spectrum upper bound](../../work/replication/path_scalar_count.md) shows why the unrestricted scalar lower theorem cannot be used on this class. It gives error \(\delta^{1-o(1)}\) from order \(\log(1/\delta)/\log\log(1/\delta)\) prescribed shifts.
