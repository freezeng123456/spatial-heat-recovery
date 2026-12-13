"""Exact integer certificates for killing_path.md. Run with Python >=3.9 and assertions on."""
from fractions import Fraction as F
from math import factorial, lcm


def finite():
    c, s, t = 72, F(25, 2), F(25)

    def load(mu):
        z = 0
        for _ in range(9):
            z = c*(mu+20+z)/(c+mu+20+z)
        return z

    m = (load(t)-load(s))/(t-s)
    r, p = c*m/(1+m), m*(2*c+s)-load(s)
    assert 0 < p < 20 and 0 < r < 20
    for mu in [s, t]:
        v = 1/(mu+r)
        w = (1+c*v)/(mu+c+p+load(mu))
        assert (mu+c)*v-c*w == 1
    print("N=12, q1 and q3", float(r), float(p))

    # Compute the normalized Poisson truncation exactly, using a common
    # denominator H so W/H = .08(400 I-A).  The ratio cancels K! H^K.
    D = lcm(r.denominator, p.denominator)
    H = 25*D
    K = 150
    tail = F(2*32**(K+1), factorial(K+1))
    assert tail < F(1,10**30)

    def heat(edge):
        q = [r, 0, p]+[20]*9
        e = [0, edge]+[c]*10+[0]
        d = [int(2*D*(400-e[i]-e[i+1]-x)) for i,x in enumerate(q)]
        w = [2*D*x for x in e]
        assert min(d) >= 0
        v = [1]*3+[0]*9
        num, den, vden = 3, 1, 1
        for k in range(1,K+1):
            v = [d[i]*v[i] + w[i]*v[i-1] + w[i+1]*v[(i+1)%12] for i in range(12)]
            vden *= 32*H
            num, den = k*H*num+sum(v[:3]), k*H*den+vden
        return F(num,3*den)

    f, g = heat(72), heat(288)
    assert F("0.00001510") < f-g-2*tail and f-g+2*tail < F("0.00001511")
    print("N=12, heats and difference", float(f), float(g), float(f-g))


# Closed intervals with integer endpoints in units 1/U. Every multiplication
# and division rounds both endpoints out. Floats are used only in display.
U = 10**52


class I:
    def __init__(self, lo, hi=None):
        self.l, self.h = lo, lo if hi is None else hi
        assert self.l <= self.h

    def __neg__(self):
        return I(-self.h, -self.l)

    def __add__(self, y):
        y = iv(y)
        return I(self.l+y.l, self.h+y.h)

    __radd__ = __add__

    def __sub__(self, y):
        return self+(-iv(y))

    def __rsub__(self, y):
        return iv(y)+(-self)

    def __mul__(self,y):
        y = iv(y)
        p = [x*z for x in (self.l,self.h) for z in (y.l,y.h)]
        return I(min(p)//U, -((-max(p))//U))

    __rmul__ = __mul__

    def __truediv__(self, y):
        y = iv(y)
        assert y.l*y.h > 0
        if y.l < 0:
            return (-self)/(-y)
        return I(self.l*U//(y.h if self.l>=0 else y.l),
                 -((-self.h*U)//(y.l if self.h>=0 else y.h)))

    def __str__(self):
        return f"[{self.l/U:.16g},{self.h/U:.16g}]"


def iv(x):
    if isinstance(x,I):
        return x
    f = F(x)*U
    assert f.denominator == 1
    return I(f.numerator)


def inside(x,l,h):
    assert iv(l).h < x.l and x.h < iv(h).l, (str(x),l,h)


err = I(-1,1)
# Geometric ratio at most 1/2 after the first omitted term.
assert 2*400**91*U < factorial(182)
assert 2*20**151*U < factorial(151)


def transfer(a,w,L):
    # For v' = g/a, g' = w*v - source (constant on one layer).
    z = w*L*L/a
    inside(z,-400,400)
    C = S = iv(1)
    for k in range(90,0,-1):
        C = 1 + C*z/(2*k*(2*k-1))
        S = 1 + S*z/(2*k*(2*k+1))
    C, S = C+err,S+err
    return C, (L/a)*S, w*L*S


def decay(x):
    inside(x,0,20)
    y = iv(1)
    for k in range(150,0,-1):
        y = 1+y*x/k
    return iv(1)/(y+err)


def continuum():
    h, a = iv(1)/12, iv("0.5")
    s,t = iv("12.5"), iv(25)

    def required(mu, p):
        # Terminal flux is A*v0 - B. Propagate the homogeneous coefficient
        # and the particular solution simultaneously from the plateau.
        v,g,b,d = iv(1),iv(0),iv(0),iv(0)
        for q,L,f in [(0,h,1),(p,h,1),(20,9*h,0)]:
            w = q+mu
            C,J,K = transfer(a,w,L)
            v,g = C*v+J*g,K*v+C*g
            b,d = C*b+J*d+(1-C)*f/w, K*b+C*d-K*f/w
        assert g.l>0 and d.h<0
        return g/(-d)-mu

    def miss(p):
        return required(t,p)-required(s,p)

    lo,hi = 4*U, 5*U
    assert miss(I(lo)).l>0 and miss(I(hi)).h<0
    for _ in range(80):
        mid = (lo+hi)//2
        y = miss(I(mid))
        if y.h<0:
            hi = mid
        else:
            assert y.l>0
            lo = mid
    assert miss(I(lo)).l>0 and miss(I(hi)).h<0
    p = I(lo,hi)
    r = required(s,p)
    inside(p,"4.96421","4.96423")
    inside(r,"14.64892","14.64895")
    print("p bracket numerator over 10^52",lo,hi)
    print("Continuum q1 and q3",r,p)

    def eig(lam, a1, integrals=False):
        v,g,norm,proj = iv(1),iv(0),iv(0),iv(0)
        for aa,q,L,f in [(a1,r,h,1),(a,0,h,1),(a,p,h,1),(a,20,9*h,0)]:
            w = q-lam
            C,J,K = transfer(aa,w,L)
            u,b = C*v+J*g, K*v+C*g
            if integrals:
                norm += (L*(v*v-g*g/(aa*w))+(u*b-v*g)/w)/2
                proj += 2*f*(b-g)/w
            v,g = u,b
        if integrals:
            assert norm.l>0
            return decay(lam*iv("0.08"))*proj*proj/norm
        return g

    def heat(a1, centers):
        out = iv(0)
        rad = U//10**12
        prev = 0
        assert len(centers)==7
        for val in centers:
            c = iv(val).l
            lo,hi = c-rad, c+rad
            assert prev < lo < hi < 240*U
            prev = hi
            assert (eig(I(lo),a1)*eig(I(hi),a1)).h<0
            out += eig(I(lo,hi),a1,True)
        assert decay(iv("19.2")).h < iv("0.000000005").l
        return out + I(0,U*5//10**9)

    f = heat(a, "12.664533757939871 22.477284330489965 37.811721411276196 62.60405494750526 96.1450925221186 139.96995948630394 194.42075851763462".split())
    g = heat(iv(2), "12.668288016239199 22.483648689301305 37.978489603640966 63.57838515109103 98.94784602766009 145.512483765703 203.95914514856298".split())
    print("Continuum enclosures (rounded for display)", f, g, f-g)
    inside(f,"0.28388430948","0.28388431449")
    inside(g,"0.28387521695","0.28387522196")
    inside(f-g,"0.00000908","0.00000911")


if __name__ == "__main__":
    assert __debug__
    finite()
    continuum()
