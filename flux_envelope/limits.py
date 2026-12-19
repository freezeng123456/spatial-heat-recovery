from fast_env import *
from multiprocessing import Pool
import csv
from scipy.stats import norm
from scipy.special import ndtr
import sys
def batch(job):
    a,n,count,idx=job
    sig=.02
    sc=sig/np.sqrt(n)
    q=charts(n,S/a)[2][1:-1]
    fine=charts(4*n,S/a)[2][4:-1:4]
    j0,g=evaluate(q,grad=True)
    truth=evaluate(charts(4*n,S/a)[2][1:-1],K=22)
    weights=np.r_[np.cumsum(g[::-1])[::-1],0.]
    sd=weights.std()
    rng=np.random.default_rng([20310711,n,idx])
    data=[]
    for it in range(count):
        xi=cumul(sig*rng.standard_normal(n))
        if a==3.:xi=-xi
        b=fine+xi
        tr=boxshift(b)
        v0=avg(b);v1=avg(tr)
        j=evaluate(v1)
        z=(j-truth)/(sc*sd)
        lin=(g@xi)/(sc*sd)
        rec=trisolve(2./n*(np.arange(1,n)==n//4),recover_r(v1)*S/n**2)
        data.append([a,n,it,sig,sd,max(abs(v0-q))/sc,max(abs(v1-q))/sc,
                     max(abs(v1-b))/sc,max(abs(v1-rec)),(j-j0)/sc,
                     z,lin,z-lin,max(abs(v1-q))<1e-13,
                     max(abs(tr-b))/sc,max(abs(xi))/sc])
    return data
if __name__=='__main__':
    with Pool(4) as pl,open('limits.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('a N id sigma predicted_sd base_sup scaled_sup scaled_change back_error heat_scaled z linear remainder at_bound shift D'.split())
        jobs=[(a,n,1024,i) for i,a in enumerate([.3,1.,3.]) for n in [64,256,1024,4096]]
        for block in pl.imap(batch,jobs):
            wr.writerows(block);f.flush()
            a,n=block[0][:2]
            r=np.array(block,dtype=float)
            print(a,n,*(round(x,5) for x in [r[:,4].mean(),r[:,5].mean(),r[:,6].mean(),r[:,7].mean(),r[:,10].mean(),r[:,10].std(),np.mean(abs(r[:,10])<1.96),np.mean(abs(r[:,12])),np.mean(r[:,13]),np.mean(r[:,14])]),np.max(r[:,8]),flush=True)
