"""Single-cell validations and divergence predictions for the three fitted models
(fitting_methods.md; Section 2.3-2.4 and Figure 3g,h):
 - fraction of simulated 22-cell experiments whose cells pass the Rajan et al. (2023) step test
   (Fisher p < 0.02; reported 25-33% for the fitted models vs 20/22 cells observed),
 - progeny regression slope after division (reported 0.68-0.70 vs 0.96 observed),
 - savings vs delay, key reinstatement and savings with divisions,
 - key-after-division and step-detectability sensitivity (cell-to-cell P1/P2).
Reads ../data/fits/fit_{A,A2,D}_local_v3.json.  Writes ../results/final_results.pkl and
../results/validation_summary.txt.  Run from code/: python validation_and_divergence.py (slow)
"""
import os, sys, json, pickle
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
os.makedirs('../results', exist_ok=True)
import stochastic_models as sm
best = {m: sm.theta_to_p(json.load(open(f'../data/fits/fit_{m}_local_v3.json'))['theta'], m) for m in ['A', 'A2', 'D']}
delays_h = np.array([0.25, 0.5, 1, 2, 4, 6, 12, 24, 48, 96, 168])
def validations(m, p, rng, n_sets=100):
    DT, KF, KB, idx, _ = sm.run_drive(m, p, sm.pulses(0, 30, 1.0, sm.U_H), 30.0, u_test=sm.U_H)
    st, c, _ = sm.simulate_cells(DT, KF, KB, idx, p['P1'], p['P2'], 22 * n_sets, rng)
    pv = np.array([sm.step_test(x)[0] for x in c.astype(int)])
    frac_sig = (pv < 0.02).mean()
    sec = []
    for x, (pp) in zip(c.astype(int), pv):
        if pp < 0.02:
            k = sm.step_test(x)[1]; a, b = x[:k], x[k:]
            s2 = min(sm.step_test(a)[0] if len(a) > 1 else 1, sm.step_test(b)[0] if len(b) > 1 else 1)
            sec.append(s2 < 0.02)
    sw = np.array([np.argmax(~row) if (~row).any() else -1 for row in st])
    edge = np.array([sm.edge_dwell(x) for x in c[:600].astype(int)])
    return dict(frac_step_sig=frac_sig, frac_second_step=np.mean(sec), switch_idx=sw, edge=edge, raster=(st[:20], c[:20]))


R={}; V={}
tdiv_grid=np.array([6,12,18,24,36,48,60,72,96])
for m in ['A','A2','D']:
    p=best[m]
    sav,first=sm.savings_vs_delay(m,p,delays_h*60)
    R[m]=dict(sav=sav,first=first,key_tr=sm.key_reinstatement(m,p),key_nv=sm.key_reinstatement(m,p,trained=False),
              nokey_tr=sm.key_reinstatement(m,p,key=False),
              key_tr_7d=sm.key_reinstatement(m,p,rest=7*24*60),
              div={T:sm.savings_with_division(m,p,T*60,tdiv_grid*60) for T in (12,24)},
              nodiv=sm.savings_with_division(m,p,1e9,tdiv_grid*60))
    rng=np.random.default_rng(23)
    v=validations(m,p,rng,n_sets=50)
    sl,ic,r2,par,prog=sm.division_regression(m,p,rng,n_cells=300)
    v.update(div_slope=sl,div_icpt=ic,div_r2=r2,div_par=par,div_prog=prog)
    DT,KF,KB,idx,_=sm.run_drive(m,p,sm.pulses(0,120,1.0,p['u_VH']),120.0,u_test=p['u_VH'])
    st,c,_=sm.simulate_cells(DT,KF,KB,idx,p['P1'],p['P2'],2000,rng)
    v['vh_switch']=np.array([np.argmax(~r) if (~r).any() else -1 for r in st])
    V[m]=v
    sw=v['switch_idx']; swv=sw[sw>=0]+1; vh=v['vh_switch']; vh=vh[vh>=0]+1
    print(m,'sav',R[m]['sav'].round(3),'first',R[m]['first'].round(3))
    print('  key first probe: trained+key(24h) %.3f trained+key(7d) %.3f naive+key %.3f trained,no key %.3f'%(R[m]['key_tr'][0],R[m]['key_tr_7d'][0],R[m]['key_nv'][0],R[m]['nokey_tr'][0]))
    print('  div12',R[m]['div'][12].round(3),' div24',R[m]['div'][24].round(3),' nodiv',R[m]['nodiv'].round(3))
    print('  step sig %.3f second %.3f switched30 %.3f dwell mean %.2f CV %.2f | VH mean %.2f CV %.2f | div slope %.2f icpt %.3f R2 %.2f'%(
        v['frac_step_sig'],v['frac_second_step'],np.mean(sw>=0),swv.mean(),swv.std()/swv.mean(),vh.mean(),vh.std()/vh.mean(),sl,ic,r2))
pickle.dump((best,R,V),open('../results/final_results.pkl','wb'))

def key_after_div(m,p,ndiv,n_train=120,u_key=0.3,n_key=10):
    rest=ndiv*24*60+24*60
    ev=[(n_train-1+k*24*60,0.5) for k in range(1,ndiv+1)]
    t0=n_train-1+rest
    stim=sm.pulses(0,n_train,1.0,1.0)+sm.pulses(t0,n_key,1.0,u_key)+sm.pulses(t0+n_key,1,1.0,1.0)
    DT,KF,KB,idx,_=sm.run_drive(m,p,stim,t0+n_key+2,u_test=1.0,events=ev)
    return sm.p_contract(sm.master(DT,KF,KB),idx,p['P1'],p['P2'])[-1]
KD={m:np.array([key_after_div(m,best[m],n) for n in range(7)]) for m in ['A','A2','D']}
for m in KD: print(m,'key probe after 0..6 divisions',KD[m].round(3))
# step detectability sensitivity: same A2/D dynamics, higher P1 / lower P2
for m in ['A2','D']:
    for P1,P2 in [(0.95,0.1),(0.9,0.05)]:
        q=dict(best[m],P1=P1,P2=P2); v=validations(m,q,np.random.default_rng(5),n_sets=20)
        print(m,P1,P2,'frac step sig %.3f'%v['frac_step_sig'])
R['key_div']=KD; pickle.dump((best,R,V),open('../results/final_results.pkl','wb'))
