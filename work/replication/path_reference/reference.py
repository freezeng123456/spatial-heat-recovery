"""Certified heat content for the Neumann cell path, using full edge access.

The edges and time are interpreted as binary64. At T=0.08 the interval also
covers rational 2/25. The coefficient matrix is formed in ball arithmetic.
See proof.md for the derivation. Call from a single thread (global flint.ctx).
"""
import math
import pathlib
import sys
import time

try:
    from flint import acb, arb, ctx
except ImportError:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] /
                           "order_impl" / "vendor"))
    from flint import acb, arb, ctx


BITS = 128
M = 28


def _clock():
    return time.perf_counter_ns(), time.process_time_ns()


def _charge(counts, phase, t):
    wall, cpu = _clock()
    counts[phase + "_wall_ns"] += wall - t[0]
    counts[phase + "_cpu_ns"] += cpu - t[1]


def _upper(b):
    """Return a checked binary64 upper bound, independent of conversion mode."""
    x = math.nextafter(float(b.upper()), math.inf)
    if not math.isfinite(x) or not arb(x) >= b.upper():
        raise ArithmeticError("Failed outward endpoint conversion")
    return x


def _solve(z, w, d, v):
    """A midpoint Thomas solve. No forward accuracy assumption is required."""
    n = len(v)
    p = [(d[0] + z).mid()]
    y = [acb(v[0])]
    for i in range(1, n):
        c = (w[i-1] / p[-1]).mid()
        p.append((d[i] + z - c*w[i-1]).mid())
        y.append((v[i] + c*y[-1]).mid())
    y[-1] = (y[-1] / p[-1]).mid()
    for i in range(n-2, -1, -1):
        y[i] = ((y[i] + w[i]*y[i+1]) / p[i]).mid()
    return y


def _residual(z, w, v, y):
    """Rigorous upper bound on infinity residual using the flux form."""
    left = acb(0)
    largest = arb(0)
    for i, target in enumerate(v):
        right = w[i]*(y[i] - y[i+1]) if i < len(w) else acb(0)
        r = z*y[i] + right - left - target
        largest = largest.max(r.abs_upper())
        left = right
    if not largest.is_finite():
        raise ArithmeticError("Nonfinite solve residual")
    return largest.upper()


def _calculate(edges, T):
    counts = {"prec_bits": BITS, "real_shifts": 1, "complex_shifts": M,
              "factorizations": M+1, "solves": M+1, "residual_checks": M+1,
              "retries": 0, "setup_cpu_ns": 0, "setup_wall_ns": 0,
              "solve_cpu_ns": 0, "solve_wall_ns": 0,
              "cert_cpu_ns": 0, "cert_wall_ns": 0}
    tick = _clock()
    inputs = [float(x) for x in edges]
    n = len(inputs) + 1
    m = n // 4
    T = float(T)
    if n % 4 or not math.isfinite(T) or T <= 0:
        raise ValueError("Require 4 | N and positive finite T")
    if any(not math.isfinite(x) or x <= 0 for x in inputs):
        raise ValueError("Require finite positive coefficients")
    counts.update(edge_reads=len(inputs), cells=n)
    w = [arb(x) * arb(T) * (n*n) for x in inputs]
    d = [w[0]] + [w[i-1]+w[i] for i in range(1, n-1)] + [w[-1]]
    v = [1] * m + [0] * (n-m)
    h, a, pi = arb(1)/4, arb(2), arb.pi()
    _charge(counts, "setup", tick)

    tick = _clock()
    alias = arb(0)
    for delta in (arb(7)/4, arb(-4)):
        c = a-delta
        alias += (c*c).exp()/(pi.sqrt()*c*((2*pi*abs(delta)/h).exp()-1))
    tail = (a*a-(M*h)**2).exp()/(pi*a*M*h)
    time_err = arb(0)
    if T == 0.08:
        rational = arb(2) / 25
        time_err = abs(arb(T)-rational)/(arb(1).exp()*arb(T).min(rational))
    raw, residual_err, worst = arb(0), arb(0), arb(0)
    _charge(counts, "cert", tick)
    for k in range(M+1):
        tick = _clock()
        g = acb(a, k*h)
        z = g*g
        y = _solve(z, w, d, v)
        _charge(counts, "solve", tick)
        tick = _clock()
        r = _residual(z, w, v, y)
        worst = worst.max(r)
        coeff = (h/pi) * (2 if k else 1)
        raw += coeff * (z.exp()*g*sum(y[:m])/m).real
        # ||g (g^2+B)^(-1)|| <= 1/a, sqrt(n/m) == 2.
        residual_err += coeff * z.real.exp() * (2*r/a)
        del y
        _charge(counts, "cert", tick)
    tick = _clock()
    interval = raw + arb(0, (alias + tail + residual_err + time_err).upper())
    lo, hi = -_upper(-interval), _upper(interval)
    value = float(raw.mid())
    if not (lo <= value <= hi and hi-lo <= 1e-12):
        raise ArithmeticError(f"Certificate too wide or inconsistent: {lo}, {value}, {hi}")
    counts.update(alias_bound=_upper(alias), tail_bound=_upper(tail),
                  time_bound=_upper(time_err) if T == 0.08 else 0.,
                  residual_bound=_upper(residual_err),
                  arithmetic_radius=_upper(raw.rad()),
                  max_residual_inf=_upper(worst))
    _charge(counts, "cert", tick)
    return dict(value=value, lo=lo, hi=hi, counts=counts)


def reference(edges, T=0.08):
    """Compute u^T exp(-TA)u with u = 1_{first quarter}/sqrt(N/4)."""
    start = _clock()
    saved = ctx.prec
    try:
        ctx.prec = BITS
        result = _calculate(edges, T)
    finally:
        ctx.prec = saved
    wall, cpu = _clock()
    result["counts"].update(total_wall_ns=wall-start[0], total_cpu_ns=cpu-start[1])
    return result
