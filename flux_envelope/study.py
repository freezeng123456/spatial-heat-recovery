"""Fixed matched and independent simulation designs. All methods see the same y."""
from envelope import *
from flux_qp import pdas,quality,system
from matched_neumann import state,h1ols,h1flux
from heat_flux_study import project
from heat_pair import heat_spectral
import csv
import argparse
from multiprocessing import Pool
from pathlib import Path
CASES=('smooth','step','barrier','rough','checker','boundlow','boundhigh','constant')
def medium(kind,n,m,idx):
    x=np.arange(1,n*m)/(m*n)
    if kind=='smooth':return np.clip(1+.65*np.sin(2*np.pi*x)+.55*(x>.5),.3,3)
    if kind=='step':return np.where((x>=.25)&(x<=.6),2.4,.8)
    if kind=='barrier':return np.where((x>.237)&(x<.268),.3,2.85)
    if kind=='rough':
        vals=np.random.default_rng([778901,idx]).uniform(np.log(.3),np.log(3),size=31)
        return np.exp(vals[np.minimum(30,(31*x).astype(int))])
    if kind=='checker':return np.where(np.arange(x.size)%2,2.95,.32)
    if kind=='boundlow':return np.full_like(x,.3)
    if kind=='boundhigh':return np.full_like(x,3.)
    if kind=='constant':return np.ones_like(x)
    raise ValueError
def input_data(row):
    tag,kind,n,m,level,idx,ols=row
    x=medium(kind,n,m,idx)
    clean=state(x).reshape(n,m).mean(1)*S
    J=heat_spectral(1/x,T)[0]
    g=np.random.default_rng(idx).normal(size=n)
    if tag=='legacy':scale=np.linalg.norm(clean)/np.sqrt(n)*10**(-level/20)
    else:scale=level
    if tag=='corr':
        a=np.exp(-1/(n*.05))
        for i in range(1,n):g[i]=a*g[i-1]+np.sqrt(1-a*a)*g[i]
    if tag=='alt':g=(-1.)**np.arange(n)
    if tag=='cos':g=np.cos(np.pi*(np.arange(n)+.5)/n)*np.sqrt(2)
    y=clean+scale*g
    return y,J,clean
def compute(row):
    tag,kind,n,m,level,idx,ols=row
    y,J,clean=input_data(row)
    b,l,u,w=chord(y)
    v=(l+u)/2
    vh=cumul(source(n)-S*state(h1flux(y/S)))
    ve,la,it,ok=pdas(y,scale=2.,start='ip',iters=15)
    if not ok:
        for scale in (.25,15.,100.,500.):
            ve,la,it,ok=pdas(y,scale=scale,start='ip',iters=30)
            if ok:break
    out=dict(design=tag,case=kind,N=n,m=m,level=level,seed=idx,true=J,D=max(abs(cumul(y-clean))),width=max(u-l),
        minwidth=min(u-l),ep_ok=int(ok),ep_it=it,kkt=quality(ve,la,*system(y)[1:]))
    assert min(u-l)>-1e-9
    def safe(p):
        return tilt(tilt(np.clip(p,l,u),True),False)
    if ols:
        vo=cumul(source(n)-S*state(h1ols(y/S)))
    def est(q):
        return evaluate(q)
    out['LP']=project(y)[0]
    out['H1flux']=est(vh)
    out['H1ols']=est(vo) if ols else np.nan
    out['Energy']=est(ve) if ok else np.nan
    out['Lower']=est(l);out['Upper']=est(u)
    out['Mean'],g=evaluate(v,grad=True)
    out['Chord']=est(w)
    out['SafeH1']=est(safe(vh))
    out['SafeOLS']=est(safe(vo)) if ols else np.nan
    out['Corrected']=out['Mean']+g@(b-v)
    return out

def settings(design):
    if design=='legacy':
        return [(design,k,n,4,d,s,True) for k in CASES[:2] for n in [64,128] for d in [30,20] for s in [7,17,27]]
    if design in ('iid','corr'):
        return [(design,k,n,4,.02,181000+10000*(design=='corr')+1000*ii+100*jj+s,True)
            for ii,k in enumerate(CASES) for jj,n in enumerate([64,128]) for s in range(32)]
    if design=='large':
        return [(design,k,n,4,.02,291000+ii*1000+jj*100+s,False)
            for ii,k in enumerate(CASES) for jj,n in enumerate([256,512]) for s in range(12)]
    if design=='stress':
        return [(z,k,n,4,d,771+s,False) for z,d in [('clean',0.),('cos',.01),('alt',.01)]
                for k in CASES for s in [0] for n in [32,64,128,256,512]]
    raise ValueError
def run(tag,pool):
    rows=settings(tag)
    with open(tag+'.csv','w',newline='') as f:
        for i,row in enumerate(pool.imap(compute,rows,chunksize=2)):
            if i==0:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader()
            w.writerow(row)
            if i%40==0:f.flush();print(tag,i,len(rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--design',nargs='+',default=['legacy','iid','corr','large','stress'])
    args=ap.parse_args()
    with Pool(args.workers) as pool:
        for tag in args.design:run(tag,pool)
