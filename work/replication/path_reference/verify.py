"""Cross-checks only, independent of production input. Run with env.sh."""
import json
import math

from reference import arb, ctx, reference
import numpy as np
from scipy.linalg import eigh_tridiagonal


def cosine(n, time):
    """Independent direct DCT-II spectral formula for constant edges = 1."""
    m = n // 4
    saved = ctx.prec
    try:
        ctx.prec = 160
        value = arb(m) / n
        for j in range(1, n):
            angle = arb(j) / (2*n)
            sj = angle.sin_pi()
            weight = ((m*2*angle).sin_pi() / (2*sj))**2 * 2 / (m*n)
            value += weight * (-4*arb(time)*n*n*sj*sj).exp()
        return value
    finally:
        ctx.prec = saved


def low_modes(edges, time):
    """An uncertified comparison with double precision eigenpairs."""
    n = len(edges) + 1
    w = n*n*edges
    d = np.r_[0., w] + np.r_[w, 0.]
    eigenvalues, vecs = eigh_tridiagonal(
        d, -w, select='i', select_range=(0, min(31, n-1)))
    weights = vecs[:n//4].sum(axis=0)**2 / (n//4)
    return float(weights @ np.exp(-time*eigenvalues))


if __name__ == "__main__":
    T = 0.08
    for n in (32, 128, 512, 2048):
        for name, edges in (
            ("constant", np.ones(n-1)),
            ("jumps", np.where(np.arange(n-1) % 5 < 3, 0.3, 3.0))
        ):
            saved = ctx.prec
            result = reference(edges, T)
            assert ctx.prec == saved
            approx = low_modes(edges, T)
            discrepancy = abs(approx - result["value"])
            result.update(n=n, name=name, scipy=approx, scipy_abs=discrepancy)
            if name == "constant":
                for time in (T, "2/25"):
                    exact = cosine(n, time)
                    result["cosine_" + str(time)] = str(exact.str(38))
                    assert arb(result["lo"]) <= exact <= arb(result["hi"])
            print(json.dumps(result), flush=True)
            assert discrepancy < 2e-9
