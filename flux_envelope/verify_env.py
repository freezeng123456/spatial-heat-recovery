"""Checks independent QP obstacle solves, feasibility, max-norm, gradients and heat."""
from fast_env import *
from heat_pair import heat_spectral
from flux_qp import sp,clarabel
from study import medium
import csv
def generic_side(b,up):
    n=len(b)+1;m=n-1
    c=(CHI if up else CLO)
    A=sp.diags([-1.,2.+c/n**2,-1.],[-1,0,1],shape=(m,m),format='csc')
    z=np.zeros(m);z[n//4-1]=2/n
    sign= -1. if up else 1.
    opts=clarabel.DefaultSettings()
    opts.verbose=False;opts.tol_feas=opts.tol_gap_rel=opts.tol_gap_abs=1e-12
    sol=clarabel.DefaultSolver(A,-z,sign*sp.eye(m,format='csc'),sign*b,[clarabel.NonnegativeConeT(m)],opts).solve()
    return np.array(sol.x)
def policy(b,up):
    n=len(b)+1
    sign=1 if up else -1
    z=np.zeros(n-1);z[n//4-1]=sign*2/n
    a=(CHI if up else CLO)/n**2
    obstacle=sign*b
    x=obstacle.copy()
    for _ in range(n+2):
        slack=lap(x)+a*x-z
        if np.max(abs(np.minimum(slack,x-obstacle)))<2.e-15:return sign*x
        solve=slack<(x-obstacle)
        ab=np.zeros((3,n-1))
        ab[0,1:]=-1.*solve[:-1]
        ab[2,:-1]=-1.*solve[1:]
        ab[1]=np.where(solve,2+a,1.)
        x=solve_banded((1,1),ab,np.where(solve,z,obstacle))
    raise ValueError('policy did not converge')
def verify(n,seed):
    rng=np.random.default_rng(seed)
    d=np.zeros(n-1);d[n//4-1]=2./n
    ref=trisolve(d,S/medium('rough',n,1,seed)/n**2)
    b=ref+(.04 if seed%2 else 2)*cumul(rng.normal(size=n))
    bb=b+.03*cumul(rng.normal(size=n))
    v=avg(b);vv=avg(bb)
    lo,hi=envelopes(b)
    assert max(abs(v-.5*(lo+hi)))<2e-12
    oneerr=0;comp=0;pol=0
    for up in [True,False]:
        q=one(b,up)
        if n<=128:
            pol=max(pol,max(abs(q-policy(b,up))))
            oneerr=max(oneerr,max(abs(q-generic_side(b,up))))
        a=(lap(q)+(CHI if up else CLO)*q/n**2-d)*(1 if up else -1)
        c=(q-b)*(1 if up else -1)
        comp=max(comp,-min(a),-min(c),max(abs(np.minimum(a,c))))
    violation=max(0,max(lap(v)+CLO*v/n**2-d),max(d-lap(v)-CHI*v/n**2))
    ratio=max(abs(v-vv))/max(abs(b-bb))
    anchor=max(abs(v-ref))/max(abs(b-ref))
    back=max(abs(trisolve(d,S*recover_r(v)/n**2)-v))
    assert ratio<=1+1e-9 and anchor<=1+1e-9
    assert violation<2e-12 and comp<2e-12
    assert np.min(hi-lo)>-1e-10 and max(abs(avg(v)-v))<1e-10
    j=evaluate(v)
    alt=heat_spectral(recover_r(v),T)[0]
    err_c=max(abs(avg(ref)-ref))
    return n,seed,oneerr if n<=128 else None,comp,violation,ratio,anchor,back,err_c,abs(j-alt),pol if n<=128 else None
def gradient_check(n):
    rng=np.random.default_rng(n)
    d=np.zeros(n-1);d[n//4-1]=2./n
    rr=1+.38*np.sin(2*np.pi*np.arange(1,n)/n)
    h=rng.normal(size=n-1)
    def q(t):return trisolve(d,S*(rr+t*h)/n**2)
    dz=trisolve(-S*h*q(0)/n**2,S*rr/n**2)
    j,g=evaluate(q(0),grad=True)
    eps=2e-4
    numeric=(evaluate(q(eps))-evaluate(q(-eps)))/(2*eps)
    return n,g@dz,numeric,abs(g@dz-numeric)
def main():
    with open('verification.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('N seed obstacle_qp_diff complementarity violation lip_ratio anchor_ratio postclip_error fixedpoint_error spectral_gap policy_gap'.split())
        for n in [16,32,64,128,256,512,1024,2048]:
            for i in range(32):w.writerow(verify(n,760066+i))
    tab=np.genfromtxt('verification.csv',delimiter=',',names=True)
    print({k:float(np.nanmax(tab[k])) for k in tab.dtype.names})
    for n in (16,32,64,128,256):print(gradient_check(n))
if __name__=='__main__':main()
