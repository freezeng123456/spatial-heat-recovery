"""Check the local alternative r=r0-sign*(sigma/sqrt(N))*h, h nonnegative.
Use common Gaussian paths across drift levels and grids in each replicate.
"""
from fast_env import *
from multiprocessing import Pool
import csv
fine_n=8192
sizes=(128,512,2048)
def batch(job):
    a,seed=job
    sign=1 if a==.3 else -1
    sigma=.02
    r=1./a
    fine=charts(fine_n,S*r)[2][1:-1]
    _,grad=evaluate(fine,grad=True)
    center=trisolve(S*fine/fine_n**2,S*r/fine_n**2)
    x0=np.max(center)
    trials=(0.,.5,1.,2.)
    truths={}
    for n in sizes:
        eps=sigma/np.sqrt(n)
        for amp in trials:
            rn=r-sign*eps*amp/x0
            assert 1./3<=rn<=1./.3
            q=charts(fine_n,S*rn)[2][1:-1]
            truths[n,amp]=q[fine_n//n-1::fine_n//n],evaluate(q)
    rng=np.random.default_rng(seed)
    out=[]
    for i in range(64):
        w=cumul(rng.normal(size=fine_n))*np.sqrt(fine_n)
        for amp in trials:
            drift=amp*center/x0
            data=w+drift
            m=max(0.,-np.min(data))
            candidate=one(fine+sign*(data-m),a==.3)
            pred=grad@(candidate-fine-sign*drift)
            for n in sizes:
                clean,truth=truths[n,amp]
                eps=sigma/np.sqrt(n)
                b=clean+sign*eps*w[fine_n//n-1::fine_n//n]
                base=charts(n,S*r)[2][1:-1]
                fit=avg(boxshift(b))
                actual=(evaluate(fit)-truth)/eps
                hit=np.max(abs(fit-base))<1e-13
                out.append([a,amp,n,seed,i,actual,pred,int(hit),int(max(data)<m)])
    return out
def show():
    tab=np.genfromtxt("transition.csv",names=True,delimiter=",")
    for a in [.3,3.]:
        for t in [0.,.5,1.,2.]:
            for n in sizes:
                r=tab[(tab['a']==a)&(tab['amp']==t)&(tab['N']==n)]
                print(a,t,n,len(r),*(round(e,5) for e in [np.mean(r['hit']),np.mean(r['expected']),np.mean(r['actual']),np.mean(r['prediction']),np.mean(abs(r['actual']-r['prediction']))]))
if __name__=='__main__':
    jobs=[(a,433800+i+100*j) for j,a in enumerate([.3,3.]) for i in range(4)]
    with Pool(4) as p, open('transition.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('a amp N seed sample actual prediction hit expected'.split())
        for block in p.imap(batch,jobs):w.writerows(block)
    show()
