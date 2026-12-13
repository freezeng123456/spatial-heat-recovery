from pathlib import Path
import math,json,statistics,collections,csv
data=[];med=statistics.median
for path in Path('raw').glob('*.jsonl'):
    n,i=map(int,path.stem.split('_'))
    meta=json.load(open(str(path)[:-6]+'ref.json'))
    for line in path.read_text().splitlines():
        d=json.loads(line)
        if 'fail' in d:print(path.stem,d['fail']);continue
        d.update(n=n,i=i,name=meta['name'],ref=meta['ref']['value'],width=meta['ref']['hi']-meta['ref']['lo'],reference=meta['refcost'],setup=meta['setup'])
        data.append(d)
print('timed,reference_width',len(data),max(d['width'] for d in data))
print('pass fail',collections.Counter((d['method'],d['mode']) for d in data if d['state']>3e-6))
print('qp flags',collections.Counter(d['extra']['status'] for d in data if d['method']=='project'))
summary=[]
for n in [32,128,512,2048]:
    for k in ['clean','rhs','state']:
        for m in ['scalar','one','project','two']:
            a=[d for d in data if d['n']==n and d['mode']==k and d['method']==m]
            b=[d for d in a if d['iteration']]
            row=dict(n=n,mode=k,method=m)
            for key in ['err','edge_mae','edge_max','disp','clip','state','residual','queries','numbers','real_input_solves','local_real','local_complex','rss']:
                row[key]=max(d.get(key,0) for d in a)
            for key in ['wall','cpu','read_wall','read_cpu','recover_wall','recover_cpu']:
                row[key]=med(d[key] for d in b)
            row['first_wall']=med(d['wall'] for d in a if not d['iteration'])
            for key in ['wall','cpu']:row['check_'+key]=med(d.get('validation',{}).get(key,0) for d in b)
            for z in a:row[z['name']]=z['err']
            summary.append(row)
            if k!='clean' or n==2048:
                print(n,k,m,*['%.3g'%row[j] for j in ('err','edge_mae','disp','state','residual')],row['clip'],row['real_input_solves'],*[round(row[j]*1e3,3) for j in ('wall','cpu','read_wall','check_wall')])
with open('summary.csv','w') as out:
    w=csv.DictWriter(out,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
print('memory',[(r['method'],r['mode'],round(r['python']/1024),round(r['rss']/2**20,2)) for r in json.load(open('raw/memory.json'))])
print('prep',[(k,med(d['setup'][k] for d in data if d['n']==2048)) for k in ['wall','cpu']])
for m in ['one','two','project','scalar']:
    a=[d for d in data if d['method']==m]
    print(m,'max error',*[max(d['err'] for d in a if d['mode']==k) for k in ('clean','rhs','state')], 'total measured calls',sum(d['queries'] for d in a),sum(d['real_input_solves'] for d in a),'retries',sum(d['real_input_solves']-d['queries'] for d in a))
