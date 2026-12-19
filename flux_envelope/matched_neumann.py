"""Independent implementation of fa4e21f's two H1 baselines and matched inputs.
The true and estimated heat functionals are evaluated spectrally for all methods.
No external fetching is required. Results use 8 settings x 3 previously fixed seeds.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import csv
import numpy as np
from scipy.linalg import solve_banded, cholesky_banded,cho_solve_banded
from scipy.sparse import diags,eye
from scipy.sparse.linalg import spsolve
from scipy.optimize import least_squares
from heat_pair import heat_spectral
from heat_flux_study import project,source,T,S
from cn_pair_audit import march

def state(a,jac=False):
    n=len(a)+1
    c=a*n*n
    bars=cholesky_banded(np.vstack((np.r_[0.,-c],S+np.r_[0.,c]+np.r_[c,0.])))
    w=cho_solve_banded((bars,False), source(n))
    if not jac:
        return w
    b=np.eye(n)[:,:-1]-np.eye(n)[:,1:]
    return w,cho_solve_banded((bars,False), b*(n*n*np.diff(w)))

def h1flux(wo):
    n=len(wo)
    def lap(size):
        d=diags([1.,-1.],[0,1],shape=(size-1,size))
        return (d.T@d).tocsc()
    L=lap(n)*n**2
    ws=spsolve(eye(n,format='csc')+1e-6*(L@L),wo)
    g=-np.diff(ws)*n
    q=np.cumsum(source(n)-S*ws)[:-1]/n
    return np.clip(spsolve(diags(g*g/n+1e-8,format='csc')+1e-5*n*lap(n-1), g*q/n),.3,3)

def h1ols(wo):
    m=len(wo)-1
    reg=np.sqrt(2e-4*np.dot(wo,wo))
    D=reg*np.diff(np.eye(m),axis=0)
    def res(a):
        return np.r_[state(a)-wo,reg*np.diff(a)]
    def deriv(a):
        return np.vstack((state(a,True)[1],D))
    return least_squares(res,1.5*np.ones(m),jac=deriv,bounds=(.3,3.),method='trf',
                         ftol=1e-6,xtol=1e-6,max_nfev=25).x

def main():
    rows=[]
    for case in ('smooth_jump','step_barrier'):
        for n in (64,128):
            x=np.arange(1,4*n)/(4*n)
            a=np.clip(1+.65*np.sin(2*np.pi*x)+.55*(x>.5),.3,3) if case=='smooth_jump' else np.where((x>=.25)&(x<=.60),2.4,.8)
            clean=state(a).reshape(n,4).mean(axis=1)
            exact=heat_spectral(1/a,T)[0]
            refcn=march(1/a,T)[0]
            for snr in (30,20):
                zz=[]
                for seed in (7,17,27):
                    wo=clean+np.random.default_rng(seed).normal(0.,np.linalg.norm(clean)/np.sqrt(n)/10**(snr/20),n)
                    flux,ols=h1flux(wo),h1ols(wo)
                    estimates=[project(S*wo)[0],heat_spectral(1/flux,T)[0],heat_spectral(1/ols,T)[0]]
                    err=[abs(y-exact)/exact for y in estimates]
                    old=[abs(march(1/co,T)[0]-refcn)/refcn for co in (flux,ols)]
                    rows.append([case,n,snr,seed,exact,refcn]+estimates+err+old)
                    zz.append(err+old)
                print(case,n,snr,*['%.6f'%x for x in np.mean(zz,axis=0)])
    with open("matched_neumann.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow("case N snr_db seed spectral_ref CN_ref J_fluxLP J_H1flux J_H1ols rel_fluxLP rel_H1flux rel_H1ols CNrel_H1flux CNrel_H1ols".split())
        w.writerows(rows)
    mat=np.array([r[-5:] for r in rows])
    print("all averages",mat.mean(0),"wins",np.bincount(mat[:,:3].argmin(1),minlength=3))
if __name__=="__main__":
    main()
