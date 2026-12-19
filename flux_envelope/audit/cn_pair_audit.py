"""Same-data pair, two independent heat evaluations, and CN startup test.
Run python3 cn_pair_audit.py in a folder with heat_pair.py. Writes cn_pair.csv.
"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import csv
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.integrate import quad
import mpmath as mp
from heat_pair import heat_mp, observation, faces, source_flux, constant

def coeff(N,T,alpha,sign):
    h = mp.mpf(1)/(2*N)
    v = source_flux([1,1],N,1/T)
    s = sign*alpha
    return [1+s*(8*T+1/mp.mpf(N)**2), (1-s*8*T)/(1+s/mp.mpf(N)**2)],-s*8*T*h/v

def march(r,T):
    n=len(r)+1
    steps=max(n//2,40)
    assert steps%2==0
    f=np.zeros(n)
    f[:n//4]=2
    c=(T*n*n/(2*steps))/np.asarray(r,float)
    cb=cholesky_banded(np.array([np.r_[0,-c],1+np.r_[0,c]+np.r_[c,0]]),
                       lower=False,check_finite=False)
    def half(x):
        return cho_solve_banded((cb,False),x,check_finite=False)
    # CN = 2*(I+dt*A/2)^(-1)-I. Replace only its first full step.
    u=half(f)
    y=np.column_stack([2*u-f,half(u)])
    for _ in range(1,steps):
        y=2*half(y)-y
    return f@y/n

def prediction(T,alpha):
    a,b=1/(1+8*T*alpha),1/(1-8*T*alpha)
    def integrand(t):
        d=np.hypot(a-b,2*np.sqrt(a*b)*np.cos(t/2))
        high=a+b+d
        low=4*a*b*np.sin(t/2)**2/high
        return (np.exp(-1/(T*high))-np.exp(-1/(T*low)))/(2*d)
    return 4*(a-b)*quad(integrand,0,np.pi,epsabs=1e-14,epsrel=1e-13)[0]/np.pi

def main():
    mp.mp.dps=62
    T,alpha=mp.mpf(2)/25,mp.mpf(1)/40
    slope=-4*T*constant(T)
    bias=prediction(float(T),float(alpha))
    const=2*np.sqrt(float(T)/np.pi)*np.exp(-1/(4*float(T)))
    print("exact heat / (2 alpha H^2)",mp.nstr(slope,20))
    print("CN difference * n",bias,"constant field bias * n",const)
    with open("cn_pair.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow("N n min_a max_a obs_sup_gap dJ_exact dJ_CN dJ_Rannacher dJ_exact_scaled dJ_CN_times_n dJ_Ran_scaled CN_amplification max_Talbot_diff const_CN_bias_times_n const_Ran_bias_times_n2".split())
        for N in [64,128,256,512,1024,2048,4096]:
            vals=[]; checks=[]; yy=[]; af=[]
            for sig in (1,-1,0):
                residues,jump=coeff(N,T,alpha,sig)
                r=faces(residues,N,jump)
                if sig:
                    af.extend(1/np.array(r,float))
                    yy.append(observation(r,N,1/T))
                ref=heat_mp(residues,N,jump,T,68)
                checks.append(abs(heat_mp(residues,N,jump,T,92)-ref))
                cn,ran=march(r,float(T))
                vals.append((ref,cn,ran))
            n=2*N
            gap=max(abs(x-y) for x,y in zip(*yy))
            assert min(af)>=.3 and max(af)<=3 and gap<mp.mpf("1e-45")
            assert max(checks)<mp.mpf('1e-28')
            dj,dc,dr=[float(a-b) for a,b in zip(*vals[:2])]
            dj0,dc0,dr0=vals[2]
            row=[N,n,min(af),max(af),float(gap),dj,dc,dr,dj*N*N/(2*float(alpha)),
                 dc*n,dr*N*N/(2*float(alpha)),dc/dj,float(max(checks)),
                 (dc0-float(dj0))*n,(dr0-float(dj0))*n*n]
            print(N,*["%.10g"%q for q in row[4:]],flush=True)
            w.writerow(row); f.flush()
if __name__=='__main__':
    main()
