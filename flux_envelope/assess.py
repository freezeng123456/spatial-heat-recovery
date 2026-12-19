import csv
import numpy as np
def main():
    rows=list(csv.DictReader(open('boundary.csv')))
    cols=list(rows[0])[9:]
    with open('validation_summary.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('group method samples mean_rel_pct q95_rel_pct mean_abs_err diffLP_pct pairedSE_pct winsLP'.split())
        print(cols)
        for kind in ('same','near','off','inner','extremes',*dict.fromkeys(r['case'] for r in rows)):
            rr=[r for r in rows if (kind in (r['case'],r['group']) or (kind=='inner' and r['group']=='same' and 'bound' not in r['case']) or (kind=='extremes' and 'bound' in r['case']))]
            val=np.array([[float(r[k]) for k in cols] for r in rr])
            truth=np.array([float(r['true']) for r in rr])[:,None]
            err=abs(val-truth);rel=100*err/truth
            print(kind,*['%.4f'%a for a in rel.mean(axis=0)])
            for j,c in enumerate(cols):
                diff=rel[:,j]-rel[:,0]
                w.writerow([kind,c,len(rr),rel[:,j].mean(),np.quantile(rel[:,j],.95),err[:,j].mean(),diff.mean(),diff.std(ddof=1)/np.sqrt(len(rr)),sum(diff<0)])
if __name__=='__main__':main()
