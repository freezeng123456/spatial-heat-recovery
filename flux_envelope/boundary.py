"""Post-discovery validation. New seeds; includes near-saturated and heterogeneous controls."""
from study import *
import itertools
def prior_bounds(n):
    return charts(n,CHI)[2][1:-1],charts(n,CLO)[2][1:-1]

def meanenv(b):
    a,c=envelopes(b)
    return .5*(a+c)

def boxshift(b):
    lo,hi=prior_bounds(len(b)+1)
    dm=max(0.,np.max(lo-b));dp=max(0.,np.max(b-hi))
    return b+(dp-dm)

def try_one(row):
    group,i,n,seed=row
    sig=.02
    x=np.arange(1,n*4)/(n*4)
    if group=='same':
        case=CASES[i]
        a=medium(case,n,4,seed)
    elif group=='near':
        # 1%, 5%, 15% of the admissible interval from either endpoint,
        # plus a sinusoidal perturbation with 40% of that distance.
        k=[.01,.05,.15][i//2]
        margin=2.7*k*(1+.4*np.sin(2*np.pi*x))
        a=.3+margin if i%2==0 else 3.-margin
        case=('near_min_' if i%2==0 else 'near_max_')+str(k)
    elif group=='off':
        # A small inclusion with the opposite bound in otherwise saturated material.
        pos=[.25,.55,.82][i//2]
        inside=np.abs(x-pos)<.02
        a=np.where(inside,3.,.3) if i%2==0 else np.where(inside,.3,3.)
        case=('min_incl_' if i%2==0 else 'max_incl_')+str(pos)
    clean=state(a).reshape(n,4).mean(axis=1)*S
    y=clean+sig*np.random.default_rng(seed).normal(size=n)
    truth=heat_spectral(1/a,T)[0]
    b=cumul(source(n)-y)
    lo,hi=prior_bounds(n)
    dp=max(0.,np.max(b-hi));dm=max(0.,np.max(lo-b))
    q=meanenv(b)
    u=meanenv(boxshift(b))
    diff=np.max(abs(q-b))
    pilot=cumul(source(n)-S*state(h1flux(y/S)))
    safe=meanenv(np.clip(pilot,b-diff,b+diff))
    o=cumul(source(n)-S*state(h1ols(y/S)))
    so=meanenv(np.clip(o,b-diff,b+diff))
    return [group,case,n,seed,sig,truth,dp,dm,diff,project(y)[0],evaluate(q),evaluate(u),
            evaluate(pilot),evaluate(safe),evaluate(o),evaluate(so)]
def main(workers):
    todo=[]
    for gg,(g,kinds) in enumerate([('same',8),('near',6),('off',6)]):
        for k in range(kinds):
            for j,n in enumerate([64,128]):
                for s in range(32):
                    todo.append((g,k,n,920000+gg*10000+k*1000+j*100+s))
    with Pool(workers) as pool,open('boundary.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('group case N seed sigma true upper_violation lower_violation tube LP Mean Boxshift H1flux TubeH1 H1ols TubeOLS'.split())
        for i,row in enumerate(pool.imap(try_one,todo,chunksize=2)):
            wr.writerow(row)
            if i%100==0:print(i,flush=True);f.flush()
if __name__=='__main__':main(4)
