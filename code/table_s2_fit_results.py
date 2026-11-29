"""Table S2 (fit_results.csv): per-target predictions and standardized residuals, fitted
parameters (with bounds), chi2, AIC and BIC for the access (A), two-timescale access (A2) and
decaying (D) models.  Reads ../data/fits/fit_{A,A2,D}_local_v3.json (final multistart local fits;
produced by run_fit.py <model> 5 followed by local_fit.py <model> with SM_TAG=_v3).
Run from code/: python table_s2_fit_results.py
"""
import os, sys, json
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
os.makedirs('../results', exist_ok=True)
import stochastic_models as sm
best = {m: sm.theta_to_p(json.load(open(f'../data/fits/fit_{m}_local_v3.json'))['theta'], m) for m in ['A', 'A2', 'D']}
import pandas as pd
tmap={'T23_hab_half':'T23','T24_hab_plateau':'T24','T31_rec_half':'T31','T32_rec_plateau':'T32','T07_frac_recovered_15min':'T07','T06_p21_train':'T06','T09_p12_low_over_high':'T09','T10_vh_slowdown':'T10','T12_vh_dwell_cv':'T12','T02_dwell_cv':'T02','T13_fracH_2p5min':'T13','T14_time_ratio':'T14','T15_stim_ratio':'T15','T40_savings_ratio':'T40'}
rows=[]; n=len(sm.TARGETS); summ={}
for m in ['A','A2','D']:
    p=best[m]; o=sm.predict(m,p); r=sm.residuals(o); chi=sum(v*v for v in r.values()); k=len(sm.BOUNDS[m])
    aic=chi+2*k; bic=chi+k*np.log(n); summ[m]=dict(chi2=chi,k=k,AIC=aic,BIC=bic)
    for key,val,sig,kind in sm.TARGETS:
        tv = o['T02_geom_cv'] if kind=='geom' else val
        rows.append(dict(model=m,row_type='target',name=key,target_id=tmap[key],target_value=tv,sigma=sig,objective_form=kind,prediction=float(o[key]),standardized_residual=r[key]))
    for nme,lo,hi,lg in sm.BOUNDS[m]:
        atb = np.isclose(p[nme],lo,rtol=1e-3) or np.isclose(p[nme],hi,rtol=1e-3)
        rows.append(dict(model=m,row_type='parameter',name=nme,prediction=p[nme],note=f'bounds [{lo},{hi}]{" log" if lg else ""}'+(' AT BOUND' if atb else '')))
    for kk,vv in [('chi2',chi),('k_free_params',k),('n_targets',n),('AIC=chi2+2k',aic),('BIC=chi2+k*ln(n)',bic)]:
        rows.append(dict(model=m,row_type='summary',name=kk,prediction=vv))
    rows.append(dict(model=m,row_type='fixed',name='U_H (5.3/4.0 mm swing ratio)',prediction=sm.U_H))
    rows.append(dict(model=m,row_type='fixed',name='CV of P2 across cells (Rajan 2023 T18)',prediction=0.7))
    rows.append(dict(model=m,row_type='fixed',name='u_write (A, A2 only)',prediction=0.5))
fr=pd.DataFrame(rows); fr.to_csv('../results/fit_results.csv',index=False)
for m in summ: print(m,{k:round(v,2) for k,v in summ[m].items()})
