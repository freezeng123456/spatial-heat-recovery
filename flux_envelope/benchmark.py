"""Serial wall time in ms. Input acquisition excluded. Same heat quadrature for every method."""
from fast_env import *
from study import input_data,h1flux,h1ols,state
from heat_flux_study import sparse,linprog
from time import perf_counter
import csv
def lp_fit(y):
    n=len(y);f=source(n);b=cumul(f-y)
    eye=sparse.eye(n-1,format='csr')
    L=sparse.diags([-1.,2.,-1.],[-1,0,1],shape=(n-1,n-1),format='csr')
    neg=-np.ones((n-1,1))
    mat=sparse.bmat([[L*n*n+CLO*eye,None],[-L*n*n-CHI*eye,None],[eye,neg],[-eye,neg]],format='csr')
    d=-np.diff(f)*n
    ans=linprog(np.r_[np.zeros(n-1),1.],A_ub=mat,b_ub=np.r_[d,-d,b,-b],bounds=(0,None),
                method='highs-ds',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not ans.success:raise ArithmeticError(ans.message)
    return ans.x[:-1]
def h1fit(y,solver):
    return cumul(source(len(y))-S*state(solver(y/S)))
def bench():
    with open('timing.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('N method rep fit_ms heat_ms total_ms J'.split())
        for n in [64,128,256,512,1024,2048,4096,8192]:
            jobs={'Envelope-C':lambda y: avg(boxshift(cumul(source(n)-y))),
                  'Envelope-Py':lambda y: .5*sum(envelopes(boxshift(cumul(source(n)-y)))),
                  'H1flux':lambda y:h1fit(y,h1flux)}
            if n<=1024:jobs['LP']=lp_fit
            if n<=256:jobs['H1ols']=lambda y:h1fit(y,h1ols)
            for k in range(-2,13):
                y,J,_=input_data(('iid','rough',n,4,.02,3310+k,False))
                results={}
                for name in np.random.default_rng(17+k).permutation(list(jobs)):
                    start=perf_counter()
                    q=jobs[name](y)
                    dt=perf_counter()
                    val=evaluate(q)
                    end=perf_counter()
                    results[name]=val
                    if k>=0:w.writerow([n,name,k,1000*(dt-start),1000*(end-dt),1000*(end-start),val])
                assert abs(results['Envelope-C']-results['Envelope-Py'])<1e-7
            print(n,flush=True)
def show():
    rows=list(csv.DictReader(open('timing.csv')))
    for n in [64,128,256,512,1024,2048,4096,8192]:
        print(n,end=' ')
        for method in ['Envelope-C','Envelope-Py','LP','H1flux','H1ols']:
            g=[r for r in rows if r['method']==method and int(r['N'])==n]
            if g: print(method, *['%.3f'%np.median([float(r[k]) for r in g]) for k in ['fit_ms','total_ms']],end=' ')
        print()
if __name__=='__main__':bench();show()
