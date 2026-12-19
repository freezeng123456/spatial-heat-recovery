"""Cross-check the numbers used in sections 9 and 12–13."""
import csv
import numpy as np
def read(p):
    with open(p+'.csv') as f:
        return list(csv.DictReader(f))
runs=read('flux_runs')
assert len(runs)==594 and sum(d['noise']=='iid' for d in runs)==576
pairs=read('cn_pair')
ext=read('cn_extended')
assert len(pairs)==len(ext)==7
for p,e in zip(pairs,ext):
    assert int(e['N'])==int(p['N'])==int(p['n'])//2
    assert float(p['obs_sup_gap'])<7e-59
    assert float(p['max_Talbot_diff'])<4e-44
    assert abs(float(e['dJ_Ran'])/float(p['dJ_exact'])-1)<.003
    print(e['N'],'CN amplification',float(e['dJ_CN'])/float(p['dJ_exact']))
assert abs(float(ext[-1]['n_times_dJ_CN'])/(-.0011272111109520888)-1)<.005
assert abs(float(pairs[-1]['dJ_exact_scaled'])+.231010733055207)<2e-8
rows=read('matched_neumann')
assert len(rows)==24
gaps=[]
for b in read('baseline_reference'):
    obs=[r for r in rows if all(b[k]==r[k] for k in ('case','N','snr_db'))]
    assert sorted(int(r['seed']) for r in obs)==[7,17,27]
    gaps.extend(abs(np.mean([float(r[k]) for r in obs])-float(b[k])) for k in ('CNrel_H1flux','CNrel_H1ols'))
assert len(gaps)==16 and max(gaps)<1e-7
M=np.array([[float(r[k]) for k in ('rel_fluxLP','rel_H1flux','rel_H1ols')] for r in rows])
print('Maximum archive discrepancy',max(gaps))
print('Spectral errors (%)',100*M.mean(axis=0),'wins',np.bincount(M.argmin(1)))
print('All consistency checks passed.')
