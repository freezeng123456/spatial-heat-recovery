# Independent finite-volume heat reference

Full edge access is used solely for reference evaluation. For $N$ cells write
$m=N/4$, $v=1_{[1,m]}$, $u=v/\sqrt m$, and
$B=TN^2D^T\operatorname{diag}(a)D$. Here $(Dy)_i=y_i-y_{i+1}$
for each interior face. No flux leaves the domain. The edges and time are
interpreted as the exact values after binary64 conversion. At $T=0.08$ the
returned enclosure additionally covers $T=2/25$. This concerns the spatially
discretized law only.

## Integral and discretization

For $x\ge0$, $a_0=2$, $g=a_0+it$, set
$f_x(t)=\exp(g^2)g/[\pi(g^2+x)]$. Its real-line integral is $e^{-x}$.
Indeed $g/(g^2+x)=\int_0^\infty e^{-gs}\cos(\sqrt x s)\,ds$.
Interchanging integrals is valid by absolute integrability of
$e^{a_0^2-t^2-a_0s}$. The inner Gaussian integral over $t$ gives
$\sqrt\pi e^{-s^2/4}$. Integrating against $\cos(\sqrt x s)/\pi$
gives the claim. The scalar target is a probability-weighted average of
these integrals over the nonnegative spectrum of $B$.

On the line $t=r+i\delta$, $c=a_0-\delta>0$, partial fractions give
$$
\left|g/(g^2+x)\right|
=\tfrac12\left|1/(g+i\sqrt x)+1/(g-i\sqrt x)\right|\le 1/c .
$$
Consequently $\int |f_x(r+i\delta)|\,dr\le e^{c^2}/(\sqrt\pi c)$.
For step $h=1/4$ the infinite trapezoid sum equals the sum of Fourier
transforms at $2\pi j/h$ by expanding the smooth, rapidly decaying
integrand's periodization. For negative frequencies shift upwards by
$7/4$ and for positive frequencies downwards by $4$. No poles intervene
and the vertical end integrals vanish by Gaussian decay. Summing the
geometric bounds on nonzero frequencies gives
$$
E_{\rm alias}\le
\sum_{\delta\in\{7/4,-4\}}
\frac{e^{(a_0-\delta)^2}}{\sqrt\pi(a_0-\delta)(e^{2\pi |\delta|/h}-1)}
<1.91\cdot10^{-19}.
$$
Omitting indices $|j|>M=28$ incurs at most
$e^{a_0^2-(Mh)^2}/(\pi a_0 Mh)<6.51\cdot10^{-22}$,
by comparing the decreasing Gaussian tail to its integral and bounding
$\int_b^\infty e^{-r^2}dr\le e^{-b^2}/(2b)$.
Both estimates are uniform in the spectrum. Conjugacy leaves 29 systems.

## Residual and finite arithmetic

The midpoint solver supplies dyadic complex vectors $y$ for
$(g^2I+B)y=v$. The original flux formula in Arb encloses the residual $r$
for these vectors. Partial fractions and the spectral theorem give
$\|g(g^2I+B)^{-1}\|_2\le 1/a_0$, whence
$$
\left|g v^T(y-(g^2I+B)^{-1}v)/m\right|
\le \sqrt{N/m}\,\|r\|_\infty/a_0.
$$
Multiply this bound by $h e^{\Re(g^2)}/\pi$ and the conjugacy multiplicity
for each node. No conditioning estimate for Thomas elimination is needed.
For the additional time convention one uses
$|e^{-\lambda T}-e^{-\lambda S}|\le |T-S|/[e\min(T,S)]$
for $\lambda\ge0$.
All quadrature terms and error bounds use 128-bit Arb/Acb balls. The sum
of the analytical bounds and residual errors is added as a symmetric radius
to the computed enclosure. Both returned binary64 endpoints are verified
against its exact enclosing endpoints after outward rounding. A failed
width or finiteness check raises an exception.

## Checks and accounting

Run `source work/env.sh` at the workspace root, then
`cd work/replication/path_reference && python verify.py`.
For constant unit edges, mode $j\ge1$ has eigenvalue
$4N^2\sin^2(j\pi/(2N))$ and squared projection
$2[\sin(mj\pi/N)/(2\sin(j\pi/(2N)))]^2/(Nm)$.
The constant mode has weight $m/N$. The 160-bit direct sum checks both
time conventions. A separate double-precision SciPy tridiagonal
eigensolver checks constant and jumping edges. For either family the
uncomputed modes $j\ge 32$ contribute at most
$\exp(-4\cdot 0.3\cdot T\cdot32^2)$ by the min-max principle and
$\sin s\ge 2s/\pi$ on $[0,\pi/2]$. This does not bound binary64
eigenpair error, so the SciPy check only diagnoses implementation mistakes.

Each call reads $N-1$ edge values once and performs 29 factorizations,
29 solves, and 29 residual passes, all linear in $N$ with linear storage.
One shift is real and 28 are complex. The same complex arithmetic is used
for all shifts. Counts report elapsed wall and process CPU nanoseconds
for setup, solve, certification including quadrature, and total call.
Import time is excluded. FLINT has global precision state. Use a single
thread per process.
