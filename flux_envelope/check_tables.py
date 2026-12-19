"""Compute report statistics from individual CSVs, no compiled dependency."""
import numpy as np
from pathlib import Path
import csv
def load(s):
    return np.genfromtxt(s+'.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
def check():
    for tag,rows in zip(['legacy','iid','corr','large','stress'],[24,512,512,192,120]):
        t=load(tag);assert len(t)==rows and np.all(t['ep_ok']==1)
        print(tag,'Nobs',len(t),'max KKT',max(t['kkt']))
    t=load('boundary')
    assert len(t)==1280 and len(set(t['seed']))==1280
    assert set(t['seed']).isdisjoint(set(load('replay')['seed']))
    methods=t.dtype.names[9:]
    err=np.array([100*abs(t[k]/t['true']-1) for k in methods]).T
    print('Mean percentage errors:',*methods)
    for k in ('same','near','off','total','ends','barrier'):
        ix=(t['group']==k)|(t['case']==k)|(k=='total')|((k=='ends')&np.isin(t['case'],['boundlow','boundhigh']))
        print(k,sum(ix),np.round(err[ix].mean(axis=0),6))
    diff=err[:,2]-err[:,0]
    assert np.isclose(diff.mean(),-.01425335089,atol=1e-7)
    assert (diff<0).sum()==700
    print('paired mean diff, SE, wins',diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff)),(diff<0).sum())
    print('q95', np.quantile(err,.95,axis=0))
    t=load('timing')
    for n in sorted(set(t['N'])):
        for k in ('Envelope-C','Envelope-Py','LP','H1flux','H1ols'):
            r=t[(t['N']==n)&(t['method']==k)]
            if len(r):
                assert len(r)==13
                print(n,k,'median fit and total ms',np.median(r['fit_ms']),np.median(r['total_ms']))
    t=load('verification')
    assert max(t['lip_ratio'])<=1+1e-8 and np.nanmax(t['policy_gap'])<1.e-11
    print('max absolute spectral difference', max(t['spectral_gap']))
    t=load('inference');assert len(t)==5760
    for n in (64,256,1024):
        r=t[(t['N']==n)&(t['case']!='saturated')]
        print(n,'coverage',r['covered'].mean(),'count',sum(r['covered']))
    assert sum(r['covered'])==1455
    t=load('limits');assert len(t)==12288
    for a in [.3,3.]:
        r=t[(t['N']==4096)&(t['a']==a)]
        print(a,'flux before/after and hit',r['base_sup'].mean(),r['scaled_sup'].mean(),(r['at_bound']==True).mean())
    t=load('heat_limit');assert len(t)==4096
    for a in [.3,3.]:
        r=t[(t['N']==4096)&(t['a']==a)]
        print(a,'heat limit MAE and corr',r['heaterr'].mean(),np.corrcoef(r['prediction'],r['actual'])[0,1])
    t=load('transition');assert len(t)==6144
    for a in [.3,3.]:
        for d in [0,.5,1.,2.]:
            r=t[(t['N']==2048)&(t['a']==a)&(t['amp']==d)]
            print(a,d,'hit/limit',r['hit'].mean(),r['expected'].mean())
    print('Stored results checked')
if __name__=='__main__':check()
