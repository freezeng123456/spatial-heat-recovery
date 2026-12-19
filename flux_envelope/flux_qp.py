"""Energy metric projection with variable curvature bounds."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.linalg import solve_banded
import scipy.sparse as sp
import clarabel
from heat_flux_study import source,cumul,shifted,T,S
from heat_pair import heat_spectral
CLO,CHI=S/3,S/.3
def lap(q):
    z=2*q.copy()
    z[1:]-=q[:-1]
    z[:-1]-=q[1:]
    return z

def trisolve(q,diag):
    a=np.empty((3,len(q)),dtype=np.result_type(q,diag))
    a[0]=a[2]=-1.
    a[1]=2+diag
    return solve_banded((1,1),a,q,check_finite=False,overwrite_ab=True)

def system(y,rho=0):
    n=len(y)
    b=cumul(source(n)-y)
    rr=np.broadcast_to(np.asarray(rho),n-1)/n**2
    d=np.zeros_like(b);d[n//4-1]=2/n
    rhs=lap(b)+rr*b
    return b,rr,d,rhs

def solve_kkt(mask,rr,d,rhs):
    m=len(d);n=m+1
    active=(mask!=0)
    # Unknowns and rows ordered q_1, lambda_1, q_2, lambda_2, ...
    dia=2+np.where(mask>0,CLO,CHI)/n**2
    K=np.zeros((7,2*m))
    K[3,0::2]=2+rr
    K[3,1::2]=~active
    K[2,1::2]=dia
    K[4,::2]=dia*active
    K[1,2::2]=-1
    K[5,:-2:2]=-1
    K[0,3::2]=-1
    K[2,2::2]=-active[:-1].astype(float)
    K[4,1:-2:2]=-1
    K[6,:-2:2]=-active[1:].astype(float)
    v=np.zeros(2*m);v[::2]=rhs;v[1::2]=d*active
    z=solve_banded((3,3),K,v,overwrite_ab=True,overwrite_b=True,check_finite=False)
    return z[::2],z[1::2]

def generic(rr,d,rhs):
    m=len(d);n=m+1
    eye=sp.eye(m,format='csc')
    L=sp.diags([-1.,2.,-1.],[-1,0,1],shape=(m,m),format='csc')
    P=(L+sp.diags(rr,0)).tocsc()
    A=sp.vstack((L+(CLO/n**2)*eye,-L-(CHI/n**2)*eye),format='csc')
    opts=clarabel.DefaultSettings()
    opts.verbose=False;opts.max_iter=160
    opts.tol_gap_abs=1e-12;opts.tol_feas=1e-12;opts.tol_gap_rel=1e-12
    ans=clarabel.DefaultSolver(P,-rhs,A,np.r_[d,-d],[clarabel.NonnegativeConeT(2*m)],opts).solve()
    zz=np.array(ans.z)
    return np.asarray(ans.x),zz[:m]-zz[m:],str(ans.status),ans.iterations

def quality(q,mult,rr,d,rhs):
    n=len(q)+1
    r=lap(q)-d
    lo=r+(CLO/n**2)*q
    hi=r+(CHI/n**2)*q
    stat=lap(q+mult)+rr*q-rhs+np.where(mult>=0,CLO,CHI)*mult/n**2
    return max(np.max(lo),np.max(-hi),np.max(abs(stat)),np.max(abs(np.minimum(mult.clip(min=0),-lo))),np.max(abs(np.minimum((-mult).clip(min=0),hi))))

def pdas(y,rho=0.,scale=1.,iters=100,start='zero'):
    b,rr,d,rhs=system(y,rho);n=len(y)
    q=b;lam=np.zeros_like(q)
    if start=='ip':q,lam,_,_=generic(rr,d,rhs)
    seen=set()
    for k in range(1,iters+1):
        g=lam+scale*(lap(q)-d)
        mask=np.where(g+scale*CLO*q/n**2>0,1,np.where(g+scale*CHI*q/n**2<0,-1,0))
        if mask.tobytes() in seen:break
        seen.add(mask.tobytes())
        q,lam=solve_kkt(mask,rr,d,rhs)
        if min(q)>0 and quality(q,lam,rr,d,rhs)<1e-13:
            return q,lam,k,True
    return q,lam,k,False
