# A bounded potential can hide a whole interval from two full vectors

## Working brief

Can two fixed resolvents determine a scalar heat response on a unit Neumann path with bounded killing? No. With conductivities in \([1/2,2]\), a common potential in \([0,20]\), and a normalized left-quarter source, the two exact vectors agree while heat differs by more than \(9\cdot10^{-6}\) on every sufficiently fine grid of size \(12m\). The same obstruction holds in the continuum. For a single fixed continuum potential sampled at every refinement, common observations have relative residuals tending to zero. The two solves have a common flat interval that a transient heat solution can detect. An [integer and interval certificate](killing_path.py) also gives a 12-cell exact pair. This result concerns the stated shifts and a volume source. It leaves open other shifts and does not apply to the endpoint source or the conservative problem.

## Model and consequence

For \(N=12m\) let \(D\) be the forward difference without mesh scaling, and let
\[
 A_N=N^2D^T\operatorname{diag}(a)D+\operatorname{diag}(q),\qquad
 u_j=2N^{-1/2}\mathbf 1_{j\le N/4},\qquad T=2/25.
\]
The two observations are \(v_s=s(sI+A_N)^{-1}u\) at \(s=25/2,25\), equivalently
\((I+T A_N)^{-1}u\) and \(2(2I+T A_N)^{-1}u\). The target is
\(F_N=u^T\exp(-T A_N)u\).

Within each pair below the potential is identical, so it may be supplied exactly. The only unknown coefficient can be a single binary choice between two known conductivity profiles. No further matrix access is assumed. On every sufficiently fine such grid, any estimator using only those two exact vectors has worst expected absolute error at least \(4.5\cdot10^{-6}\), by the triangle inequality applied to its common output distribution. This is an information obstruction for these two shifts. Neither high precision nor residual certification distinguishes the exact pair. The construction does not assert a timing advantage or compare implementations.

## 1. An exact finite example

Take \(N=12\) and all conductivities equal to \(1/2\) except the first, which may be \(1/2\) or \(2\). Write \(c=72\), the common scaled edge conductance away from the first edge. Set
\(q=(r,0,p,20,\ldots,20)\). For each shift \(s\), start at \(z=0\) and iterate
\[
 z\gets\frac{c(s+20+z)}{c+s+20+z}
\]
nine times to obtain \(Z(s)\), the load on cell 3 after eliminating cells 4 through 12. Put
\[
 b=\frac{Z(25)-Z(25/2)}{25/2},\qquad
 r=\frac{cb}{1+b},\qquad p=b(2c+25/2)-Z(25/2).
\]
Both values are rational, with \(r\approx17.21187\), \(p\approx14.38533\).

Drop the common scalar factor in the source so the first three right-hand sides are 1. For either shift, set cells 1 and 2 to \(v=1/(s+r)\) and cell 3 to \(w=(1+cv)/(s+c+p+Z(s))\). Cells 1 and 3 satisfy their equations. Cell 2 needs \((s+c)v-cw=1\), equivalent to \(p+Z(s)=b(2c+s)\), which holds at both shifts. Thus the first edge carries zero flux for either observed vector, independently of its conductivity.

The function `finite()` in [the certificate](killing_path.py) verifies the rational identities and
\[
 0.00001510<F_{12}(1/2)-F_{12}(2)<0.00001511.
\]
Indeed \(P=I-A_{12}/400\) is symmetric, nonnegative and substochastic, so \(|u^T P^k u|\le1\). The exponential is the Poisson mixture with mean 32. Normalizing its terms through degree 150 gives a rational approximation. The unnormalized tail is bounded by \(2\cdot32^{151}/151!<10^{-30}\). Here \(0\le u^T P^k u\le1\), so this also bounds the error from replacing the mixture by its conditional one.

## 2. A common flat interval

Use the Neumann operator \(A=-(a v')'+qv\) on \([0,1]\) with source \(u=2\mathbf1_{[0,1/4]}\). Take four layers of lengths \((1,1,1,9)/12\). Their conductivities are \((\alpha,1/2,1/2,1/2)\) with \(\alpha=1/2\) or \(2\), and potentials are \((r,0,p,20)\). For constructing resolvents take the source \(f=u/2\). A constant solution on the first layer must equal \(v_0=1/(s+r)\). Its flux \(g=a v'\) vanishes at the end of that layer.

For \((s+A)v=f\) propagate \((v,g)\) from that point to 1. On any constant layer of length \(L\) set \(w=q+s\), \(z=wL^2/a\) and
\[
 C(z)=\sum_{k\ge0}\frac{z^k}{(2k)!},\qquad
 S(z)=\sum_{k\ge0}\frac{z^k}{(2k+1)!}.
\]
The right-end values obey
\[
 \binom{v_+-f/w}{g_+}
 =\begin{pmatrix} C & (L/a)S\\ wLS & C\end{pmatrix}
 \binom{v_--f/w}{g_-}.
\]
This follows by solving \(v'=g/a,\ g'=wv-f\). Continuity of value and flux supplies the interface conditions. The terminal flux is \(B_s(p)v_0-D_s(p)\) with \(B_s,D_s>0\), by the positive transfer and the sign of the forcing. Consequently the required plateau potential is
\[
 R_s(p)=B_s(p)/D_s(p)-s.
\]
Let \(M(p)=R_{25}(p)-R_{25/2}(p)\). The certificate brackets a sign change in \(M\) in a closed interval \(J\) of width below \(10^{-23}\) around \(4.96422000669186\). The endpoints are specified reproducibly by 80 bisections of \([4,5]\) in the integer arithmetic of the script. Throughout \(J\),
\(14.64892<R_{25/2}(p)<14.64895\).
Take any root in \(J\) and \(r=R_{25/2}(p)\). The two resulting resolvents are constant throughout the first layer and independent of \(\alpha\).

## 3. Certified heat gap

For a spectral parameter \(\lambda\), use the same transfer with \(w=q-\lambda\) and zero forcing, propagating from \((v,g)=(1,0)\) at the left endpoint. The zeros of the final flux are precisely Neumann eigenvalues, by uniqueness of the initial value problem. The eigenfunctions are continuous with continuous flux and have simple eigenvalues. Inside one layer, for \(w\ne0\),
\[
 \int v=\frac{g_+-g_-}{w},\qquad
 \int v^2=\tfrac12\left[L\left(v_-^2-\frac{g_-^2}{a w}\right)
  +\frac{v_+ g_+-v_-g_-}{w}\right].
\]
Indeed \(v^2-g^2/(a w)\) is constant and \((vg)'=g^2/a+w v^2\). The contribution to heat is \(e^{-T\lambda}(\int uv)^2/\int v^2\).

For every \(p\in J\) and \(r=R_{25/2}(p)\), the [certificate](killing_path.py) proves seven disjoint sign changes for each conductivity using rational endpoints at distance \(10^{-12}\) on either side of each center in the code. All brackets are inside \((0,240)\). The variational principle gives \(\lambda_k\ge (k\pi)^2/2\), indexing from zero. Hence \(\lambda_7>240\) and these are the first seven eigenvalues. The omitted heat lies in \([0,e^{-19.2}]\subset[0,5\cdot10^{-9}]\) by normalization of \(u\). Evaluating the seven contributions by intervals gives the strict bounds
\[
 \begin{aligned}
 0.28388430948 &<F(1/2)<0.28388431449,\\
 0.28387521695 &<F(2)<0.28387522196,\\
 9.08\cdot 10^{-6}&<F(1/2)-F(2)<9.11\cdot10^{-6}.
 \end{aligned}
\]
The sign and integral tests cover the full bracket for the coefficients. The finite-precision arithmetic in the proof uses closed intervals with integer endpoints in units of \(10^{-52}\), rounding out after multiplication and division. For \(|z|<400\), truncating \(C,S\) after index 90 costs less than \(2\cdot400^{91}/182!<10^{-52}\), using the geometric ratio bound. The exponential is handled by reciprocating the degree-150 series for \(e^x\), \(0<x<20\), with tail below \(2\cdot20^{151}/151!<10^{-52}\). All signs, parameter bounds, exclusions of zero denominators and the final gap are checked with integers. Float conversions are for display only. Run \(\texttt{python3 killing\_path.py}\) with assertions enabled.

## 4. Exact vector equality on arbitrarily fine grids

Use \(N=12m\) cells, mesh \(h=1/N\), and the same four potential layers with cell counts \((m,m,m,9m)\). Set edge \(a_j=\alpha\) for \(1\le j\le m\), and \(a_j=1/2\) afterwards. The value at the interface edge \(j=m\) is immaterial for the matching solves. With \(g_j=a_j(v_{j+1}-v_j)/h\), the discrete equations are
\[
 g_j=g_{j-1}+h(w_jv_j-f_j),\qquad v_{j+1}=v_j+h g_j/a_j,\qquad g_0=g_N=0.
\]
Omit the last value update. For the resolvent solve take \(w_j=s+q_j\). Starting with \(v_1=1/(s+r)\), the first \(m\) values and \(v_{m+1}\) are identical, and \(g_m=0\). As before the terminal flux is \(B_{s,N}(p)v_1-D_{s,N}(p)\), independent of \(\alpha\). Set \(R_{s,N}=B_{s,N}/D_{s,N}-s\).

The coefficient maps converge uniformly on \(J\) to their continuum counterparts. To see this, augment the state with the constant 1. One step on a constant layer is \(I+hG+O(h^2)\), where \(G(v,g,1)^T=(g/a,wv-f,0)^T\); its exact counterpart is \(\exp(hG)\). The norms of all products are uniformly bounded by \(\exp(CNh)\), and telescoping bounds the product error by \(C'Nh^2\). Choosing either adjacent conductivity on a fixed number of interface edges changes that error by \(O(h)\) at most. The omitted last value update does not affect terminal flux. The limiting denominator has a positive minimum on \(J\).

The signs of \(R_{25,N}-R_{25/2,N}\) at both endpoints of \(J\) are therefore preserved for every sufficiently large \(m\). By continuity choose \(p_N\in J\) where the difference is zero, and \(r_N=R_{25/2,N}(p_N)\). These coefficients are in \([0,20]\). They give exact equality of both resolvent vectors between the two conductivities at that same \(N\).

For completeness, the heat gap transfers by the same recurrence. On any subsequence one may extract a further subsequence on which \(p_N\to p_*\in J\) and \(r_N\to R_{25/2}(p_*)\). For the homogeneous equation with \(w_j=q_j-\lambda\), the terminal flux and the sampled eigenfunctions from \((1,0)\) converge uniformly over \(0\le\lambda\le240\) by the same product estimate. Each of the seven limiting sign brackets thus contains a discrete eigenvalue. There are no others below 240 for sufficiently large \(N\), since
\[
 \lambda_{7,N}\ge 2N^2\sin^2(7\pi/(2N))\longrightarrow 49\pi^2/2>240
\]
by comparison with the constant half-conductivity path. Each bracketed root converges to its unique limiting root, and the corresponding normalized projection weights converge by Riemann sums. The omitted discrete heat is bounded by \(5\cdot10^{-9}\), exactly as in the certificate. The strict interval bounds with that tail included force a gap greater than \(9\cdot10^{-6}\) eventually on every such subsequence. This proves the asserted bound for all sufficiently large multiples of 12. The argument is asymptotic and does not give the first such grid size.

## 5. One fixed potential and common, vanishing residuals

Fix a single continuum root \(p\) and its \(r\) from §2 and sample the four layers on every grid without retuning. The same heat separation holds eventually by the spectral argument. For each shift, form one common vector from the cell-center samples of the normalized continuum solution, multiplied by \(N^{-1/2}\), that is, samples of \(2s v/\sqrt N\) in the notation of §2. Its relative residual in \((sI+A_N)v_s=s u\) is \(O(\sqrt h)\) for either conductivity. At cells away from interfaces and ends, the pointwise truncation error before normalization is \(O(h^2)\). At the finitely many adjacent cells it is bounded. Indeed the solution and first derivative are continuous even at the conductivity jump, where the derivative vanishes on both sides. One-sided second derivatives are bounded, and the Neumann endpoint derivatives vanish. Taylor expansion therefore gives \(O(h)\) flux errors at those edges and \(O(1)\) divergence errors. Multiplication by \(\sqrt h\) gives the stated Euclidean residual. Since \(A_N\succeq0\), the absolute Euclidean vector errors also tend to zero. Thus a fixed physical potential suffices to defeat a mesh-uniform vanishing error bound from residuals alone, independently of the exact-pair construction.
