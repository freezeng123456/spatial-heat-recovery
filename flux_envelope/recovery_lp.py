"""Constructive l1 recovery from one noisy block-averaged shifted field.

Run with heat_pair.py alongside this file. Only the common observation and
the coarse dimension enter recover(). The error is measured independently
against both fine media. The same vector is used for both (unknown) truths.
"""
import sys
import csv
from time import perf_counter
import mpmath as mp
import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded
from scipy.optimize import linprog
from heat_pair import medium, match, faces, observation, heat_mp, heat_spectral


def recover(y, t=.08):
    n = len(y)
    h = 1/n
    f = np.zeros(n)
    f[:n//4] = 2
    # q lives on interior faces. D x = x_i-x_{i+1}.
    d = sparse.diags([np.ones(n-1), -np.ones(n-1)], [0,1], shape=(n-1,n)).tocsr()
    lap = (d @ d.T).tocsr()
    eye = sparse.eye(n-1)
    z = h*(d @ f)
    # Scale the face rows by 1/h^2 to make voltage violations visible.
    lo = lap/h**2 + eye/(3*t)
    hi = lap/h**2 + eye/(.3*t)
    a = sparse.bmat([[lo, None], [-hi, None],
                     [d.T/h, -sparse.eye(n)], [-d.T/h, -sparse.eye(n)]], format="csr")
    b = np.r_[z/h**2, -z/h**2, f-y, y-f]
    ans = linprog(np.r_[np.zeros(n-1), np.ones(n)], A_ub=a, b_ub=b,
                  bounds=(0,None), method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9})
    if not ans.success:
        raise ArithmeticError(ans.message)
    q = ans.x[:n-1]
    if np.min(q) <= 0:
        raise ArithmeticError("Nonpositive flux in numerical solution")
    r = t*(z - lap @ q)/(h*h*q)
    violation = max(0., 1/3-r.min(), r.max()-1/.3)
    r = np.clip(r, 1/3, 1/.3)
    # Check the actual feasible readout after clipping, including LP error.
    c = t/(r*h*h)
    ab = np.vstack((np.r_[0.,-c], 1+np.r_[c,0.]+np.r_[0.,c], np.r_[-c,0.]))
    x = solve_banded((1,1), ab, f)
    fit = np.mean(abs(x-y))
    lp_defect = max(0., fit - ans.fun/n)
    val, tail = heat_spectral(r, t)
    return val, fit, lp_defect, violation, tail


def main():
    mp.mp.dps = 55
    t = mp.mpf(2)/25
    s0 = 1/t
    rng = np.random.default_rng(20261219)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow("N,m,delta,noise,lower_pair,worst_error,ratio_to_pair,estimate,mean_abs_fit,lp_fit_defect,raw_r_violation,spectral_tail,seconds".split(","))
    # Warm-up.
    recover(np.full(8,.5))
    for n in (8,16,32,64,128,256,512):
        m = 2
        r0, r1 = medium(m, 0), medium(m, 1)
        jump = match(r0, r1, n, s0)
        y = np.array(observation(faces(r0,n), n, s0),dtype=float)
        j0, j1 = float(heat_mp(r0,n,0,t,68)), float(heat_mp(r1,n,jump,t,68))
        lower = abs(j1-j0)/2
        directions = {"smooth":np.cos(np.pi*(np.arange(n)+.5)/n),
                      "spike":np.eye(1,n,n//4)[0],
                      "normal":rng.normal(size=n)}
        for delta in (0., 1e-5, 1e-3):
            for tag, noise in (directions.items() if delta else [("clean",np.zeros(n))]):
                if delta:
                    noise = noise*delta/np.sqrt(np.mean(noise**2))
                start = perf_counter()
                val, fit, defect, violation, tail = recover(y+noise)
                elapsed = perf_counter()-start
                err = max(abs(val-j0),abs(val-j1))
                assert err >= lower - 1e-14
                out.writerow([n,m,delta,tag,lower,err,err/lower,val,fit,defect,violation,tail,elapsed])
                sys.stdout.flush()


if __name__ == "__main__":
    main()
