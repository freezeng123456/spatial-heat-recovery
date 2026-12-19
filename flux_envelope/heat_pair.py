"""A one-shift indistinguishability experiment on 1-D Neumann heat chains.

Run python3 heat_pair.py  (NumPy, SciPy and mpmath). Use --full for all
combinations. CSV goes to stdout, diagnostics go to stderr. No data files
are needed. All indices in the derivation count faces starting from one.
"""
import argparse
import csv
import math
import os
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import mpmath as mp
import numpy as np
from scipy.linalg import eigh_tridiagonal


def medium(m, label):
    """Residues 0 through m-1. The internal faces have residues 1,...,m-1."""
    return [1 + mp.cospi(mp.mpf(2) * (j + label * (m // 2)) / m) / 2
            for j in range(m)]


def cell(r, h, s):
    """Unimodular transfer matrix. Return trace and internal continuant."""
    a, b, c, d = 1, 0, 0, 1
    for resistance in r[1:]:
        t = 2 + s * h * h * resistance
        a, b, c, d = t * a - c, t * b - d, a, b
    p = a
    trace = (2 + s * h * h * r[0]) * a - c + b
    return trace, p


def green(trace, n):
    """Diagonal entry at n/4 of the inverse Dirichlet Toeplitz matrix."""
    y = mp.acosh(trace / 2)
    return (mp.sinh(n * y / 4) * mp.sinh(3 * n * y / 4) /
            (mp.sinh(y) * mp.sinh(n * y)))


def source_flux(r, n, s, jump=0):
    h = 1 / mp.mpf(n * len(r))
    trace, p = cell(r, h, s)
    v = green(trace, n)
    return 2 * h * p * v / (1 + s * h * h * jump * p * v)


def match(r0, r1, n, s0):
    h = 1 / mp.mpf(n * len(r0))
    t0, p0 = cell(r0, h, s0)
    t1, p1 = cell(r1, h, s0)
    assert abs(t0 - t1) < mp.mpf("1e-48")  # roundoff in the continuant
    q0 = source_flux(r0, n, s0)
    return 2 * (p1 - p0) / (s0 * h * p1 * q0)


def faces(r, n, jump=0):
    k = len(r) * n
    a = [r[j % len(r)] for j in range(1, k)]
    a[k // 4 - 1] += jump
    return a


def observation(edges, n, s):
    """Thomas solve of the original CELL system, independent of Schur reduction."""
    k = len(edges) + 1
    m = k // n
    v = [mp.mpf(0)] + [k**2 / r for r in edges] + [mp.mpf(0)]
    beta, rhs = [mp.mpf(0)], [mp.mpf(0)]
    for j in range(k):
        den = s + v[j] * (1 - beta[-1]) + v[j+1]
        beta.append(v[j+1] / den)
        rhs.append((s * (2 if j < k // 4 else 0) + v[j] * rhs[-1]) / den)
    x = [0] * k
    x[-1] = rhs[-1]
    for j in range(k - 2, -1, -1):
        x[j] = rhs[j+1] + beta[j+1] * x[j+1]
    return [mp.fsum(x[i:i+m]) / m for i in range(0, k, m)]


def state_gap(x, y):
    return mp.sqrt(mp.fsum((a-b)**2 for a, b in zip(x, y)) / len(x))


def heat_spectral(edges, t):
    """Direct Neumann eigensolve. Return heat scalar and discarded tail bound."""
    k = len(edges) + 1
    c = k**2 / np.array(edges, dtype=float)
    last = min(k - 1, 20)
    lam, v = eigh_tridiagonal(np.r_[0., c] + np.r_[c, 0.], -c,
                              select='i', select_range=(0, last))
    weights = (v[:k // 4].sum(axis=0) * 2 / np.sqrt(k))**2
    # The zero eigenspace contributes exactly 1/4.
    y = .25 + np.exp(-float(t) * lam[1:]) @ weights[1:]
    return y, 0. if last == k - 1 else math.exp(-float(t) * lam[-1])


def heat_mp(r, n, jump, t, degree):
    """High precision inverse Laplace transform of the full scalar response."""
    def transform(s):
        return (1 - 2 * source_flux(r, n, s, jump)) / s
    return mp.invertlaplace(transform, t, method="talbot", degree=degree)


def heat_kernel(t):
    if not t:
        return mp.inf
    a = mp.mpf(1) / 4
    return mp.fsum(mp.exp(-k*k/t) - mp.exp(-(k+a)**2/t)
                   for k in range(-5, 6)) / mp.sqrt(4 * mp.pi * t)


def constant(t):
    """Continuum constant. Image sum and quadrature are numerical checks."""
    def integrand(x):
        if x == 0 or x == mp.pi / 2:
            return mp.sqrt(t/mp.pi) * heat_kernel(t)
        a, b = mp.sin(x), mp.cos(x)
        return 2*t*a*b*heat_kernel(t*a*a)*heat_kernel(t*b*b)
    conv = mp.quad(integrand, [0, mp.pi/4, mp.pi/2])
    y = 1 / mp.sqrt(t)
    g = mp.sinh(y/4)*mp.sinh(3*y/4)/(y*mp.sinh(y))
    return conv / g - heat_kernel(t)


def asymptotic(m, common):
    chi = (1 - mp.cospi(mp.mpf(2)*(m//2)/m))/(4*m*m*mp.sinpi(mp.mpf(1)/m)**2)
    return 4 * chi * common


def one(m, n, target, t):
    s0 = 1 / t
    r0, r1 = medium(m, 0), medium(m, 1)
    jump = match(r0, r1, n, s0)
    a0, a1, bare = faces(r0, n), faces(r1, n, jump), faces(r1, n)
    lo, hi = 1 / max(a0 + a1), 1 / min(a0 + a1)
    if lo < .3 or hi > 3:
        raise ValueError("Inadmissible pair; increase N or change m.")
    y0 = observation(a0, n, s0)
    mismatch = state_gap(y0, observation(a1, n, s0))
    raw = state_gap(y0, observation(bare, n, s0))
    assert mismatch < mp.mpf("1e-40") and raw > mp.mpf("1e-15")
    j0, j1 = heat_mp(r0, n, 0, t, 68), heat_mp(r1, n, jump, t, 68)
    a, tail0 = heat_spectral(a0, t)
    b, tail1 = heat_spectral(a1, t)
    verify = max(abs(a-j0), abs(b-j1))
    if verify > mp.mpf('1e-7'):
        raise ArithmeticError("Double-precision reconstruction disagrees")
    ext = abs(heat_mp(r1, n, jump, t, 92)-heat_mp(r0, n, 0, t, 92)-(j1-j0))
    assert ext < mp.mpf("1e-28")
    gap = j1-j0
    return [m, n] + [mp.nstr(x, 14) for x in
            (jump, lo, hi, mismatch, raw, j0, j1, gap, gap*n*n, target,
             abs(gap)/2, verify, max(tail0, tail1), ext)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    mp.mp.dps = 55
    t = mp.mpf(2)/25
    common = constant(t)
    print("convolution / g - k =", mp.nstr(common, 18), file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow("m,N,kappa,a_min,a_max,observation_gap,unmatched_gap,J0,J1,heat_gap,scaled_gap,limit,half_gap,spectral_diff,spectral_tail,precision_check".split(','))
    for m in ([2,3,4,8,16] if args.full else [2,3,4]):
        for n in ([8,16,32,64,128,256,512] if args.full else [16,64,256]):
            writer.writerow(one(m, n, asymptotic(m, common), t))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
