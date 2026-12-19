from pathlib import Path
import numpy as np
import csv
def load(tag):return list(csv.DictReader(open(tag+'.csv')))
def metrics(rows,rel=True):
    cols=list(rows[0])[13:]
    vals=np.array([[float(r[c]) for c in cols] for r in rows])
    truth=np.array([float(r['true']) for r in rows])[:,None]
    return cols,abs(vals-truth)/(truth if rel else 1)
def main():
    with open('summary.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['design','case','count','method','mean_relative_pct','median_relative_pct','q95_relative_pct','MAE','mean_difference_vs_mean_envelope_pct','paired_SE_pct'])
        for tag in ['legacy','iid','corr','large','stress']:
            rows=load(tag)
            print(tag,len(rows),'fail',sum(r['ep_ok']=='0' for r in rows),'minwidth',min(float(r['minwidth']) for r in rows),'worst KKT',max(float(r['kkt']) for r in rows))
            for a in (['all']+list(dict.fromkeys(r['case'] for r in rows)) if tag!='stress' else ['clean','cos','alt']):
                rr=[r for r in rows if a in ['all',r['case'],r['design']]]
                names,er=metrics(rr);ab=metrics(rr,False)[1]
                if a=='all':print('methods',names)
                print(a,*(round(100*np.mean(c),4) for c in er.T))
                for j,c in enumerate(er.T):
                    if np.all(np.isnan(c)):continue
                    diff=c-er[:,names.index('Mean')]
                    w.writerow([tag,a,len(rr),names[j],100*c.mean(),100*np.median(c),100*np.quantile(c,.95),ab[:,j].mean(),100*diff.mean(),100*diff.std(ddof=1)/np.sqrt(len(rr))])
if __name__=='__main__':main()
