"""Read-only audit of the first saved reading at each distinct case + shift.
All checks are post hoc. No new sites, fields, parameter choices or heat predictions.
Run after source work/env.sh via python -B work/replication/path_cost_checks.py.
"""
import json, math, sys, time, resource
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
start=(time.perf_counter(),time.process_time())
root=Path(__file__).resolve().parent
raw=root/'path_bench'/'raw'
sys.path.insert(0,str(raw.parent))
from methods import matrix, source, read, solve, noise_vector, np, DELTA
from flint import arb,ctx
ctx.prec=128
def load(name): return json.loads((raw/(name+'.json')).read_text())
rule=load("setup")["prior"]["rule"]
def upper(v):
    f=math.nextafter(float(v.upper()),math.inf)
    assert arb(f)>=v
    return f
def ball(x):return [arb(float(q)) for q in x]
def residual(a,x,z,u):
    X=ball(x)
    current=arb(0)
    norm=arb(0)
    scale=arb(2)*len(x)**2/(25*arb(z))
    for j,t in enumerate(X):
        nxt=scale*arb(float(a[j]))*(t-X[j+1]) if j<len(a) else arb(0)
        r=t+nxt-current-u[j]
        norm+=r*r
        current=nxt
    return norm.sqrt()
def dist(x,y):
    s=arb(0)
    for v,w in zip(ball(x),ball(y)):
        s+=(v-w)**2
    return s.sqrt()
totals=Counter()
worst=Counter()
def register(name,v):
    worst[name]=max(worst[name],upper(v))
for path in sorted(raw.glob("*.jsonl")):
    n,i=map(int,path.stem.split('_'))
    f=load(f"fields{n}")["cases"][i]
    edges=np.array(f['edges'])
    M=matrix(edges)
    u=source(n)
    U=[arb(2)/arb(n).sqrt()]*(n//4)+[arb(0)]*(3*n//4)
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    assert len(rows)==72
    R={(row['method'],row['mode']):row for row in rows if not row['iteration']}
    assert len(R)==12
    for q in rows:
        baseline=R[q['method'],q['mode']]
        assert all(q[k]==baseline[k] for k in ('bills','queries','numbers','local_real','local_complex','real_input_solves','value','err'))
        assert q['state']<=DELTA and (q['mode']=='state' or q['residual']<=DELTA)
    clean={}
    for mode in ('clean','rhs','state'):
        v=noise_vector(u,np.asarray(f['residual']),mode)
        scalar=[]
        for method in ('scalar','two'):
            row=R[method,mode]
            for bill in row['bills']:
                z=bill['z']
                x,meta=read(M,u,z,mode,v)
                assert meta==bill
                totals['reads']+=1
                totals['real_solves']+=bill['solves']
                r=residual(edges,x,z,U)
                assert r<=arb(meta['residual'])
                if mode=="clean":clean[z]=(x,r)
                if mode=="state":
                    h,e=clean[z]
                    r=e+dist(x,h)
                assert r<=arb(meta['state_bound']) and r<=arb(DELTA)
                register(f'{mode}_read',r)
                if method=='scalar':
                    y=float(u@x)
                    scalar.append(y)
                    dot=abs(arb(y)-sum(ball(x[:n//4]))*U[0])
                    assert dot+r<=arb(DELTA)
                    register('dot_error',dot)
                    register(f'{mode}_scalar_bound',dot+r)
                elif z==1:
                    for meth in ('one','project','two'):
                        assert R[meth,mode]['bills'][0]==bill
                        fit=load(f'{path.stem}_{meth}_{mode}_fit')
                        a=np.array(fit['edges'])
                        assert np.array_equal(x,np.asarray(fit['x']))
                        assert min(a)>=.3 and max(a)<=3
                        y=solve(matrix(a),u,1.)
                        assert np.linalg.norm(y-x)==R[meth,mode]['disp']
                        totals['fit_solves']+=1
                        d=dist(x,y)+residual(a,y,1,U)
                        register(f'{mode}_{meth}_fit',d)
                        if meth=='project':assert d<=arb(DELTA)
        pred=math.fsum([float(rule['a'])]+[float(w)*y for w,y in zip(rule['w'],scalar)])
        assert pred==R['scalar',mode]['value']
        exact=F(rule['a'])+sum(F(w)*F(y) for w,y in zip(rule['w'],scalar))
        error=abs(F(pred)-exact)
        assert error<F(1,10**13)
        register("scalar_evaluation_roundoff",arb(error.numerator)/error.denominator)
# Exact counterexample brackets for the quarter-source Wronskian.
def scaled_W(a,n=32):
    c=F(2,25)*n*n*a
    def solve_pair(s):
        p,b=s+c,F(1)
        pivot=[(p,b)]
        for k in range(1,n):
            p,b=s+c*(1 if k==n-1 else 2)-c*c/p,F(int(k<n//4))+c*b/p
            pivot.append((p,b))
        z=F(0)
        for p,b in pivot[:0:-1]: z=(b+c*z)/p
        return (1+c*z)/(s+c),z
    x,w=solve_pair(1)
    y,v=solve_pair(2)
    return 4*n*n*(w*y-x*v)
wa,wb=scaled_W(F(2,5)),scaled_W(F(1,2))
assert F(-223,1000)<wa<F(-222,1000) and F(339,1000)<wb<F(340,1000)
totals['rational_solves']=4
print('Exact bracket verified for N^3 W_1',float(wa),float(wb))
print('All checks passed',dict(totals))
print('Max upper bounds',dict(sorted(worst.items())))
print('Check elapsed wall and process CPU seconds, peak RSS bytes on macOS',time.perf_counter()-start[0],time.process_time()-start[1],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
