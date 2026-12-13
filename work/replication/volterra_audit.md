# Independent check of the exact path family

I found no correction to [the deterministic argument](path_shift_count.md) or [the symmetric family, §1](path_shift_random.md) for \(T>0\) and strict ellipticity contrast. This check stops before the probabilistic argument.

**Coordinate and inverse.** Since \(x_t=-\rho\), the physical flux is \(-a\rho v_t\). At the interface \(\rho(d)=1\), so the two matching equations give the left cosh coefficient \(-2B_2/\mathcal D\). Subtracting the background gives the positive sign in (5). Put \(\tau_0=0,\ \tau_j=t_j-\tau_{j-1}\). Eliminating \(t_j\) leaves the ordered simplex cut by \(\tau_{j-2}<\tau<d-\tau_{j-1}\). Its volume is bounded by \(d^{j-1}/(j-1)!\). The only constant boundary for \(j\ge2\) is the lower one for \(j=2\), where the right limit at zero is \(\int q^2\). These multilinear bounds justify the analytic inverse with derivative \(I\). Expansion at zero gives the exact identity
\[
e^{-h(0)}\left(\int_0^d\rho-d\right)=-2\int_0^d t\beta(t)\,dt .
\]
For the symmetric family \(\int t\beta(t)dt=\tfrac14\int(1+y)f(y)dy=0\). The support of \(\beta\) lies in \([7/16,9/16]\). Reflection cancels the denominator perturbation. The Jacobian \(1/2\) leaves \(2/k\) in \(G_s\).

**Heat check.** After two spatial derivatives and division by s the exponential coefficients are \(8/\sqrt{as}\) for the signed image pairs in (10) and \(1/(2\sqrt{as})\) for the symmetric pairs in (3), before image weights. The normalized imaginary-axis periods are \(4\pi aT\) and \(8\pi aT\), respectively. In both cases the lowest frequency occurs once. Independently, grouping (3) by period-two translations and taking Fourier coefficients gives
\[
G''(y)=-4\sum_{n\ge1}(-1)^n\sin^2(\pi n/4)e^{-aT\pi^2 n^2}\cos(\pi n y).
\]
These terms agree with the residues of \(e^{sT}\partial_y^2 G_s/s\) at \(-a\pi^2n^2\), including the removable singularities at multiples of four. Thus the heat functional survives removal of constants on every open subinterval. The contour estimates only need interior real arguments for image expansion. Continuity gives endpoint values.

**Extrapolation.** In (13) the last-column cofactor sign \((-1)^{m+1}\) cancels the \(m-1\) signs in \(x_j-z\). The integration variables interlace strictly except on a null set. After a column permutation the absolute real quotient is a positive convex mixture up to scale. Averaging the negative logarithms on either retained end set gives \(|p_j|\ge\exp[-16(m-1)/(3d)]\) at some point there. This covers \(m=1\) with the empty product. Coincident rates combine, polynomial limits use at most \(D+1\) additional rates, and the circle radii \(d/4\) and \(b/8\) both fit the required strips. No frequency separation enters.
