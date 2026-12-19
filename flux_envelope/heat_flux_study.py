"""Independent tests of flux projection and the invisible sinusoidal flux.
Run with heat_pair.py and recovery_lp.py from this bundle on the same path.
Python 3, scipy, numpy, mpmath. Optional --compare runs earlier state-L1 fit.
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import csv
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import solve_banded
from scipy.optimize import linprog
from heat_pair import heat_spectral
from recovery_lp import recover

T = .08
S = 1/T
def source(n):
    f = np.zeros(n)
    f[:n//4] = 2.
    return f

def shifted(r):
    n = len(r)+1
    c = T*n*n/r
    a = np.vstack([np.r_[0., -c], 1+np.r_[0.,c]+np.r_[c,0.], np.r_[-c,0.]])
    return solve_banded((1,1),a,source(n))

def cumul(x):
    return np.cumsum(x-x.mean())[:-1]/len(x)

def project(y):
    n = len(y)
    f = source(n)
    b = cumul(f-y)
    unit = sparse.eye(n-1, format='csr')
    lap = sparse.diags([-1.,2.,-1.],[-1,0,1],shape=(n-1,n-1),format='csr')
    neg = -np.ones((n-1,1))
    mat = sparse.bmat([[lap*n*n+(S/3)*unit,None],[-lap*n*n-(S/.3)*unit,None],
                     [unit,neg],[-unit,neg]],format='csr')
    d = -np.diff(f)*n
    sol = linprog(np.r_[np.zeros(n-1),1.], A_ub=mat, b_ub=np.r_[d,-d,b,-b],
                  bounds=(0,None), method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-9, "dual_feasibility_tolerance":1e-9})
    if not sol.success:
        raise ArithmeticError(sol.message)
    q = sol.x[:-1]
    assert min(q)>0
    raw = T*(d-n*n*(lap@q))/q
    r = np.clip(raw,1/3,1/.3)
    defect = max(0.,max(abs(cumul(f-shifted(r))-b))-sol.fun)
    return heat_spectral(r,T)[0],sol.fun,defect,max(abs(r-raw))

def pair(n,m,eps):
    k=n*m
    j=np.arange(1,k)
    v=np.zeros(k+1)
    v[1:-1]=solve_banded((1,1),np.vstack([-np.ones(k-1),np.full(k-1,2+S/k**2),-np.ones(k-1)]),
                             (j==k//4)*2./k)
    z=v*(np.sin(np.pi*(np.arange(k+1)%m)/m)**2)*(eps/n**2)
    r=(v[1:-1]+T*k*k*np.diff(z,n=2))/(v[1:-1]+z[1:-1])
    assert min(r)>=1/3 and max(r)<=1/.3
    y0,y1=[shifted(a).reshape(n,m).mean(1) for a in (np.ones(k-1),r)]
    j0,j1=[heat_spectral(a,T)[0] for a in (np.ones(k-1),r)]
    return n,m,eps,1/r.max(),1/r.min(),max(abs(y1-y0)),j1-j0,(j1-j0)*n**2/eps

def save(path,cols,rows):
    with open(path,'w',newline='') as f:
        out=csv.writer(f)
        out.writerow(cols.split())
        out.writerows(rows)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--compare",action="store_true")
    a.add_argument("--rep",type=int,default=96)
    opt=a.parse_args()
    print("numpy",np.__version__,"scipy",scipy.__version__,flush=True)
    pairs=[pair(n,m,eps) for n in [8,16,32,64,128,256] for m in [2,3,4,8,16] for eps in [.025,-.025]]
    save('flux_pairs.csv','N m epsilon min_a max_a obs_gap heat_gap scaled',pairs)
    for n in [8,16,32,64,128,256]:
        ss=np.array([u[-1] for u in pairs if u[0]==n]).reshape(-1,2).mean(1)
        print("symmetric slope",n,ss,flush=True)
    rng=np.random.default_rng(20261219)
    logs=[]
    summ=[]
    for n in [16,32,64,128,256,512]:
        m=4
        i=np.arange(1,n*m)
        pos=i/(n*m)
        # A fixed layered medium, jumps need not coincide with coarse faces.
        aa=np.select([pos<.173, pos<.381, pos<.734], [.45,2.2,.67], default=1.6)
        r=1/aa
        y0=shifted(r).reshape(n,m).mean(1)
        j0=heat_spectral(r,T)[0]
        e=.02
        positions=(np.arange(n)+.5)/n
        cases=[('clean',np.zeros(n)),('low',e*np.sqrt(2)*np.cos(np.pi*positions)),
               ('alternating',e*(-1.)**np.arange(n))]
        cases.extend(('iid',e*rng.normal(size=n)) for _ in range(opt.rep))
        for it,(pattern,noise) in enumerate(cases):
            y=y0+noise
            val,obj,defect,clip=project(y)
            old=abs(recover(y)[0]-j0) if opt.compare else np.nan
            logs.append((n,m,it,pattern,np.sqrt(np.mean(noise**2)),max(abs(cumul(noise))),j0,
                         val,abs(val-j0),old,obj,defect,clip))
        rr=np.array([u[8:10] for u in logs if u[0]==n and u[3]=='iid'])
        mean=rr.mean(0)
        se=rr.std(0,ddof=1)/np.sqrt(opt.rep)
        row=[n,opt.rep,*mean,*se,mean[0]*np.sqrt(n)/e,*[u[8] for u in logs if u[0]==n and u[3]!='iid']]
        print(row,flush=True)
        summ.append(row)
    save('flux_runs.csv','N m id noise rms D true_J fit_J err_flux err_state_l1 lp_obj fit_defect clip',logs)
    save('flux_summary.csv','N replicates flux_MAE state_l1_MAE flux_SE state_l1_SE normalized clean_err low_err alt_err',summ)
if __name__=="__main__":
    main()
