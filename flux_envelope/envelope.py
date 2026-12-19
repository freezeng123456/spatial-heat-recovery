"""Two one-sided generalized envelopes for one-shift heat recovery."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.linalg import solve_banded
from functools import lru_cache
from heat_flux_study import source,cumul,T,S
from flux_qp import lap,trisolve,CLO,CHI

def concave(t,b):
    # Least piecewise-linear concave majorant by a monotone hull.
    js=[]
    for i in range(len(b)):
        while len(js)>1:
            j,k=js[-2:]
            if (b[k]-b[j])*(t[i]-t[k])>(b[i]-b[k])*(t[k]-t[j]):break
            js.pop()
        js.append(i)
    return np.interp(t,t[js],b[js])

@lru_cache(None)
def charts(n,c):
    # Include boundary nodes in transformed coordinates.
    h=1./n
    x=np.arange(n+1)-n/2
    gam=2*np.arcsinh(np.sqrt(c)*h/2)
    phi=np.cosh(gam*x)
    t=np.tanh(gam*x)
    d=np.zeros(n-1);d[n//4-1]=2*h
    base=np.r_[0.,trisolve(d,c*h*h),0.]
    return t,phi,base

def tilt(v,up):
    n=len(v)+1
    t,phi,base=charts(n,CHI if up else CLO)
    s=1 if up else -1
    y=(np.r_[0.,v,0.]-base)/phi
    return (base+s*phi*concave(t,s*y))[1:-1]

def envelopes(b):
    upper=tilt(tilt(b,True),False)
    lower=tilt(tilt(b,False),True)
    return lower,upper

def recover_r(v,check=False):
    n=len(v)+1
    d=np.zeros_like(v);d[n//4-1]=2/n
    r=(d-lap(v))*(T*n*n)/v
    if check:
        assert min(v)>0 and min(r)>1/3-.001 and max(r)<1/.3+.001,(n,min(v),min(r),max(r))
    return np.clip(r,1/3,1/.3)

@lru_cache(None)
def contour(K=22):
    mu=.14*K;dt=3./K;w=1+1j*np.arange(K+1)*dt
    z=mu*w**2
    a=mu*dt/np.pi*w*np.exp(z)
    a[1:]*=2
    return z,a

def evaluate(v,K=22,grad=False):
    n=len(v)+1;d=np.zeros(n-1,complex);d[n//4-1]=2/n
    r=recover_r(v,check=True)
    z,a=contour(K)
    Q=np.stack([trisolve(d,r*S*zz/n**2) for zz in z])
    j=float(np.real(np.sum(a*(1-2*Q[:,n//4-1])/z)))
    if not grad:return j
    B=np.real(a@(Q*Q))/v
    return j,-n*(lap(B)+(S*r/n**2)*B)

def chord(y):
    b=cumul(source(len(y))-y)
    l,u=envelopes(b)
    d=u-l
    a=np.diff(np.r_[0.,d,0.])
    z=np.diff(np.r_[0.,b-l,0.])
    t=np.clip((a@z)/max(a@a,1e-45),0.,1.)
    return b,l,u,l+t*d
