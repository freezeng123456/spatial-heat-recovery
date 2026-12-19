"""Coupled Monte Carlo check of the *heat* limit at both conductivity endpoints.
The limit surrogate uses a finer Brownian grid and one obstacle, not refitting the data.
"""
from fast_env import *
from multiprocessing import Pool
import csv
fine_n=16384
sizes=(64,256,1024,4096)
def sample(j):
    a,seed,reps=j
    sig=.02
    fine=charts(fine_n,S/a)[2][1:-1]
    jf,gradient=evaluate(fine,grad=True)
    refs={n:charts(n,S/a)[2][1:-1] for n in sizes}
    rng=np.random.default_rng(seed)
    ans=[]
    low=(a==.3)
    sign=1 if low else -1
    for idx in range(reps):
        W=cumul(rng.normal(size=fine_n))*np.sqrt(fine_n)
        # W oriented towards the interior of the feasible interval
        m=max(0.,-min(W))
        lifted=one(fine+sign*(W-m),low)-fine
        pred=gradient@lifted
        for n in sizes:
            eps=sig/np.sqrt(n)
            jump=fine_n//n
            q=refs[n]
            b=fine[jump-1::jump]+eps*sign*W[jump-1::jump]
            fitted=avg(boxshift(b))
            actual=(evaluate(fitted)-jf)/eps
            fe=np.max(abs((fitted-q)/eps-lifted[jump-1::jump]))
            ans.append([a,seed,idx,n,actual,pred,abs(actual-pred),fe,int(max(abs(fitted-q))<1.e-13),int(max(W)<m)])
    return ans
def show():
    t=np.genfromtxt("heat_limit.csv",delimiter=",",names=True)
    for a in [.3,3.]:
        for n in sizes:
            g=t[(t['a']==a)&(t['N']==n)]
            x,y=g['actual'],g['prediction']
            print(a,n,len(g),*(round(j,6) for j in (x.mean(),y.mean(),np.mean(abs(x-y)),np.corrcoef(x,y)[0,1],
                  np.mean(g['fluxerr']),np.mean(g['hit']!=g['expected']),np.mean(g['hit']),np.mean(g['expected']))))
if __name__=='__main__':
    jobs=[(a,391200+i+100*k,128) for k,a in enumerate([.3,3.]) for i in range(4)]
    with Pool(4) as pool,open('heat_limit.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('a seed sample N actual prediction heaterr fluxerr hit expected'.split())
        for block in pool.imap(sample,jobs):w.writerows(block)
    show()
