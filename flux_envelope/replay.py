"""Retrospective application of the box correction to the initial experiments."""
from study import *
from boundary import boxshift,meanenv
def main():
    with open("replay.csv","w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow('design case N m seed level true Boxshift LP Mean DeltaB'.split())
        for tag in ['legacy','iid','corr','large','stress']:
            rows=list(csv.DictReader(open(tag+'.csv')))
            assert len(rows)==len(settings(tag))
            for row,job in zip(rows,settings(tag)):
                des,cas,n,m,s,sd,_=job
                assert (row['case'],int(row['N']),int(row['seed']))==(cas,n,sd)
                y,j0,_=input_data(job)
                assert abs(float(row['true'])-j0)<1e-10
                b=cumul(source(n)-y);z=boxshift(b)
                j=evaluate(meanenv(z)) if np.any(z!=b) else float(row['Mean'])
                wr.writerow([des,cas,n,m,sd,s,j0,j,row['LP'],row['Mean'],z[0]-b[0]])
    rows=list(csv.DictReader(open('replay.csv')))
    for des in dict.fromkeys(r['design'] for r in rows):
        rr=[r for r in rows if r['design']==des]
        J=np.array([float(r['true']) for r in rr])
        e=np.array([float(r['Boxshift']) for r in rr])
        print(des,len(rr),'corrected',sum(float(r['DeltaB'])!=0 for r in rr),100*np.mean(abs(e/J-1)))
if __name__=='__main__':main()
