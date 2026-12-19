"""Evaluate a plug-in standard error without exposing the true medium or sigma to the estimator."""
from fast_env import *
from study import medium
from multiprocessing import Pool
import csv
def stderr(g,y):
    w=np.r_[np.cumsum(g[::-1])[::-1],0.]
    return np.std(w)*np.sqrt(.5*np.mean(np.diff(y)**2)/len(y))
def row(args):
    n,mode,seed=args
    sig=.02
    m=4
    if mode in ['smooth','step','rough']:
        a=medium(mode,n,m,337)
    elif mode=='constant': a=np.ones(n*m-1)
    elif mode=='saturated': a=np.full(n*m-1,.3)
    else:raise ValueError
    d=np.zeros(m*n-1);d[n*m//4-1]=2/(n*m)
    true_q=trisolve(d,S/a/(m*n)**2)
    jt=evaluate(true_q,K=22)
    clean=source(n)-n*np.diff(np.r_[0.,true_q[m-1::m],0.])
    res=[]
    rng=np.random.default_rng(seed)
    for t in range(384):
        y=clean+sig*rng.standard_normal(n)
        b=cumul(source(n)-y)
        q=avg(boxshift(b))
        j,g=evaluate(q,grad=True)
        se=stderr(g,y)
        z=(j-jt)/se
        res.append([n,mode,t,seed,jt,j,se,z,int(abs(z)<1.95996398454)])
    return res
if __name__=='__main__':
    with Pool(4) as pl,open('inference.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('N case id seed truth estimate estimated_se z covered'.split())
        jobs=[(n,mode,351436+231*i+n) for i,mode in enumerate(['constant','smooth','step','rough','saturated']) for n in [64,256,1024]]
        for result in pl.imap(row,jobs):
            wr.writerows(result);f.flush()
            z=np.array([r[-2] for r in result])
            print(result[0][:2],z.mean(),z.std(),np.mean(abs(z)<1.95996398454),flush=True)
