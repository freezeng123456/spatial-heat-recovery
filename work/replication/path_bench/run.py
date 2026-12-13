import sys,hashlib,os,time,json,random,secrets,resource,traceback,tracemalloc
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
for row in Path('FROZEN.sha256').read_text().splitlines():
    h,p=row.split()
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
raw=Path('raw')
raw.mkdir()
def encode(x):return json.dumps(x,default=lambda v:v.tolist(),allow_nan=False)
def save(name,v): (raw/(name+'.json')).write_text(encode(v))
seed=secrets.randbits(50)
save('seed',dict(seed=seed,python=sys.version))
rng=random.Random(seed)
now,cpu=time.perf_counter,time.process_time
def run(f,*args):
    t,c=now(),cpu()
    out=f(*args)
    return out,dict(wall=now()-t,cpu=cpu()-c)
t,c=now(),cpu()
from methods import *
sys.path[:0]=[str(base/p) for p in ('path_reference','path_holdout','mass_rule')]
from cases import fields
from reference import reference
from safe import enclose
imports=dict(wall=now()-t,cpu=cpu()-c)
def getrule():
    prior=[json.loads(z) for z in (base/'mass_test/raw/1_independent.jsonl').read_text().splitlines() if z]
    first=next(x for x in prior if x['stage']=='setup')
    return first
prior,readcost=run(getrule)
rule=prior['rule']
cert,certtime=run(enclose,rule['a'],rule['s'],rule['w'],DELTA)
assert len(rule['s'])==22 and cert['hi']<.000469
save('setup',dict(imports=imports,prior=prior,retrieval=readcost,check=certtime,cert=cert))
tasks=[]
for n in [32,128,512,2048]:
    cases,construction=run(fields,seed,n)
    save('fields'+str(n),dict(cases=cases,time=construction))
    tasks.extend((n,i,z) for i,z in enumerate(cases))
rng.shuffle(tasks)
def check_fit(a,u,x):
    v=solve(matrix(a),u,1.)
    return np.linalg.norm(v-x)
for n,i,z in tasks:
    tag=str(n)+'_'+str(i)
    edges=np.asarray(z['edges'],float)
    assert len(edges)==n-1 and min(edges)>=.3 and max(edges)<=3.
    M,ms=run(matrix,edges)
    u=source(n)
    ref,refcost=run(reference,edges,T)
    save(tag+'ref',dict(name=z['name'],setup=ms,ref=ref,refcost=refcost))
    methods=['one','two','project','scalar']
    schedule=[(m,k) for m in methods for k in ['clean','rhs','state']]
    noise={k:noise_vector(u,np.asarray(z['residual'],float),k) for k in ['clean','rhs','state']}
    with open(raw/(tag+'.jsonl'),'x') as f:
        for it in range(6):
            rng.shuffle(schedule)
            for m,k in schedule:
                try:
                    row,a,x=compare(m,M,u,k,noise[k],rule)
                    y=row['value']
                    err=max(abs(y-ref['lo']),abs(y-ref['hi']))
                    row.update(iteration=it,err=math.nextafter(err,math.inf),delta=y-ref['value'],rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    if a is not None:
                        disp,tm=run(check_fit,a,u,x)
                        row.update(edge_mae=float(np.mean(abs(edges-a))),edge_max=float(np.max(abs(edges-a))),disp=disp,validation=tm,check_real=1)
                        if it==0:save(tag+'_'+m+'_'+k+'_fit',dict(edges=a,x=x))
                except Exception as ex:row=dict(iteration=it,method=m,mode=k,fail=str(ex),trace=traceback.format_exc())
                f.write(encode(row)+'\n');f.flush()
    print(tag,z['name'],ref['value'],refcost['wall'],flush=True)
    if n==2048 and i==0:
        records=[]
        for m,k in schedule:
            tracemalloc.start()
            try:
                row,_,_=compare(m,M,u,k,noise[k],rule)
                records.append(dict(method=m,mode=k,python=tracemalloc.get_traced_memory()[1],rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            finally:tracemalloc.stop()
        save('memory',records)
