"""Rational check of the h^2 derivative in killing_audit.md. No external imports."""
from fractions import Fraction as F
from math import factorial


class Box:
    """Closed intervals, no rounding."""

    def __init__(self, left, right=None):
        self.l = F(left)
        self.r = self.l if right is None else F(right)
        assert self.l <= self.r

    def __add__(self, other):
        b = box(other)
        return Box(self.l+b.l, self.r+b.r)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.r, -self.l)

    def __sub__(self, other):
        return self + (-box(other))

    def __mul__(self, other):
        b = box(other)
        terms = [x*y for x in (self.l, self.r) for y in (b.l, b.r)]
        return Box(min(terms), max(terms))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = box(other)
        assert b.l > 0
        return self * Box(1/b.r, 1/b.l)


def box(x):
    return x if isinstance(x, Box) else Box(x)


def positive_series(z, n):
    # Sum z^k/(2k+n)! for n=0,1. Bound the whole remaining positive
    # tail by twice its first term, using the upper endpoint of z.
    assert 0 <= z.l <= z.r <= 64 and n in (0, 1)
    P = sum((z.l**k / factorial(2*k+n) for k in range(32)), F(0))
    Q = sum((z.r**k / factorial(2*k+n) for k in range(32)), F(0))
    assert z.r * 2 < (66+n)*(65+n)
    return Box(P, Q + 2*z.r**32/factorial(64+n))


def coefficient(s):
    p = Box("4.96421", "4.96423")
    r = Box("14.64892", "14.64895")
    a = Box("0.5")
    v, g, dv, dg = Box(1)/(s+r), Box(0), Box(0), Box(0)
    for q, L, f in [(Box(0), Box("1/12"), 1), (p, Box("1/12"), 1),
                    (Box(20), Box("3/4"), 0)]:
        w = q+s
        b = w/a
        z = b*L*L
        C, S = positive_series(z, 0), positive_series(z, 1)
        J, K = S*L/a, S*L*w
        dC = -b*L*K/a/24
        dJ = b*(J/8-L*C/a/24)
        dK = -b*(K/8+w*L*C/24)
        e = Box(f)/w
        y = v-e
        dv, dg = C*dv+J*dg+dC*y+dJ*g, K*dv+C*dg+dK*y+dC*g
        v, g = C*y+J*g+e, K*y+C*g
    return dg


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for s, lo, hi in [(F(25, 2), -29, -28), (F(25), 100, 101)]:
        d = coefficient(s)
        assert lo < d.l <= d.r < hi
        scale = 10**6
        print(s, "h² coefficient interval in millionths", d.l*scale//1,
              -((-d.r)*scale//1))
