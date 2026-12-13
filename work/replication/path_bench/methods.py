"""Normalized resolvents on the cell path. Physical shift equals z/T."""
from pathlib import Path
import sys,math,time
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/p) for p in ('laplace_impl/vendor','order_impl/vendor','mass_cert','mass_compare')]
import clarabel
import numpy as np
from scipy.sparse import diags,eye,hstack,vstack,csc_matrix
from scipy.linalg import solve_banded
T=.08
DELTA=3.e-6
MINA=.3
MAXA=3.
def source(n):
    u=np.zeros(n);u[:n//4]=1/math.sqrt(n//4)
    return u
def matrix(edges):
    n=len(edges)+1
    c=edges*(T*n*n)
    B=np.zeros((3,n))
    B[0,1:]=B[2,:-1]=-c
    B[1]=np.r_[0.,c]+np.r_[c,0.]
    return B
def solve(M,rhs,z):
    B=M.astype(np.result_type(M.dtype,z),copy=True)
    B[1]+=z
    return solve_banded((1,1),B,rhs,overwrite_ab=True,check_finite=False)
def diagnostic(M,x,z,b):
    current=M[2,:-1]*np.diff(x)
    left=np.r_[current,0.]
    right=np.r_[0.,current]
    r=x-b+(left-right)/z
    # Conservative padding for the backward error of this residual calculation.
    size=np.linalg.norm(x)+np.linalg.norm(b)+2*np.linalg.norm(current)/z
    guard=(64+4*len(x))*np.finfo(float).eps*size
    return r,float(np.linalg.norm(r)+guard)
def read(M,u,z,mode,v):
    # Stated noise fields are fixed for all queried sites, including both arms.
    b=u+.8*DELTA*v if mode=='rhs' else u
    x=solve(M,z*b,z)
    r,err=diagnostic(M,x,z,b)
    steps=0
    while err>DELTA*.04 and steps<2:
        x-=solve(M,z*r,z)
        r,err=diagnostic(M,x,z,b)
        steps+=1
    if mode=='state':x+=.8*DELTA*v
    _,res=diagnostic(M,x,z,u)
    state=res if mode!='state' else err+.8*DELTA+1e-13
    return x,dict(z=z,solves=steps+1,solver=err,residual=res,state_bound=state)
def prefix(a):
    # For zero total, use the shorter sum at each face.
    f=np.cumsum(a)[:-1]
    n=len(a);m=n//2
    f[m:]=-np.cumsum(a[::-1])[n-m-2::-1] if n>2 else f[m:]
    return f
def ratio(top,bot):
    a=np.divide(top,bot,out=np.full_like(top,MINA),where=bot!=0)
    return np.clip(a,MINA,MAXA),int(np.sum((a<MINA)|(a>MAXA)|(bot==0)))
def flux(u,x):
    n=len(u)
    x=x+np.mean(u-x)
    return ratio(prefix(u-x),(-np.diff(x))*(T*n*n))
def wronskian(u,x,y):
    # y here is (B+2I)^(-1)u, so divide the normalized reading by 2 before calling.
    n=len(u)
    src=u*(y-x)+x*y
    tail=np.cumsum(src[::-1])[-2::-1]
    w=(x[1:]*y[:-1]-x[:-1]*y[1:])
    return ratio(tail,w*(T*n*n))
def project(u,x):
    # v=sqrt(n)*x and F=prefix(sqrt(n)*(u-x))/n are the optimization variables.
    n=len(u)
    I=eye(n,format='csc')
    D=diags([np.ones(n-1),-np.ones(n-1)],[0,1],shape=(n-1,n),format='csc')
    J=eye(n-1,format='csc')
    A=vstack([hstack([I,n*D.T]),hstack([T*n*MINA*D,-J]),hstack([-T*n*MAXA*D,J])],format='csc')
    b=np.r_[u*math.sqrt(n),np.zeros(2*n-2)]
    scale=1.e5
    P=diags(np.r_[np.full(n,scale),np.zeros(n-1)],format='csc')
    q=np.r_[-scale*math.sqrt(n)*x,np.zeros(n-1)]
    settings=clarabel.DefaultSettings()
    settings.verbose=False; settings.max_threads=1;settings.max_iter=90
    settings.tol_gap_rel=1e-13;settings.tol_gap_abs=1e-11;settings.tol_feas=1e-11
    result=clarabel.DefaultSolver(P,q,A,b,[clarabel.ZeroConeT(n),clarabel.NonnegativeConeT(2*n-2)],settings).solve()
    v=np.asarray(result.x[:n])/math.sqrt(n)
    a,clip=flux(u,v)
    return a,clip,dict(status=str(result.status),iterations=result.iterations,qp_displacement=np.linalg.norm(v-x))
def local_heat(a,u):
    # Fixed parabolic quadrature on reconstructed path only.
    M=matrix(a)
    v=1+1j*np.arange(79)/12.
    z=v*v
    wt=np.exp(z)/(12*math.pi*v)
    wt[1:]*=2
    val=[wt[0].real*(u@solve(M,u,1.))]
    for c,d in zip(z[1:],wt[1:]):
        val.append((d*(u@solve(M,c*u,c))).real)
    return math.fsum(val)
def compare(method,M,u,mode,v,rule):
    t,c=time.perf_counter(),time.process_time()
    sites=rule['s'] if method=='scalar' else [1.,2.] if method=='two' else [1.]
    inputs=[];bills=[]
    for s in sites:
        x,meta=read(M,u,s,mode,v)
        inputs.append(float(u@x) if method=='scalar' else x)
        bills.append(meta)
    rt,rc=time.perf_counter()-t,time.process_time()-c
    extra={}
    a=None
    clips=0
    if method=='scalar':
        value=math.fsum([float(rule['a'])]+[float(w)*x for w,x in zip(rule['w'],inputs)])
    else:
        if method=='one':a,clips=flux(u,inputs[0])
        elif method=='two':a,clips=wronskian(u,inputs[0],inputs[1]/2)
        elif method=='project':a,clips,extra=project(u,inputs[0])
        else:raise ValueError(method)
        value=local_heat(a,u)
    w,d=time.perf_counter()-t,time.process_time()-c
    data=dict(method=method,mode=mode,value=value,wall=w,cpu=d,read_wall=rt,read_cpu=rc,recover_wall=w-rt,recover_cpu=d-rc,
              queries=len(sites),numbers=len(sites)*(1 if method=='scalar' else len(u)),real_input_solves=sum(q['solves'] for q in bills),
              local_real=int(a is not None),local_complex=78*int(a is not None),clip=clips,extra=extra,bills=bills,
              state=max(q['state_bound'] for q in bills),residual=max(q['residual'] for q in bills))
    return data,a,(inputs[0] if a is not None else None)
def noise_vector(u,v,mode):
    if mode=='state':
        r=np.ones(len(u));r[::2]=-1.
        v=r/math.sqrt(len(u))+.5*u
    return v/np.linalg.norm(v)
