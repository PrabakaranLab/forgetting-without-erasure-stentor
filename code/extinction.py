"""
Extinction phenomena: access (layered, append-only) model vs Rescorla-Wagner.
Time unit: days. Contexts: 'A','B','C'. A trial is a CS presentation, with or
without the US.

ACCESS MODEL
- Every training session writes its OWN permanent layer e with sign
  +1 (CS->US, acquisition) or -1 (CS->noUS, extinction). Strength:
  S_e += w * (target - prediction), clipped at >= 0 (written, never erased).
- Each layer is tagged with the key at writing: context c_e and time t_e.
- Retrieval weight of layer e at test (context c, time t, US-gate g):
    a_e = [ (1-k_ctx) + k_ctx * 1{c == c_e} ] * exp(-(t - t_e)/T_drift)  for k_ctx, T_drift
  ASSUMPTION (Bouton 2004): inhibitory (extinction) layers are more
  context- and time-specific than excitatory ones:
    excitatory: k_ctx=0.2, T_drift=inf ; inhibitory: k_ctx=0.9, T_drift=10 d.
  US exposure opens a US-keyed gate g (decay tau_US = 2 d) that adds access to
  excitatory layers written with the US: a_e += g * 1{sign=+1}.
- Prediction  V = sum_e a_e * sign_e * S_e ;  response = V clipped to [0,1].

RESCORLA-WAGNER (unlearning comparison)
- One association V: V += alpha*(lambda - V); extinction lambda=0.
  Context association V_ctx also learns (standard RW); response = V_CS + V_ctx.
"""
import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import numpy as np
INF=np.inf
class Access:
    def __init__(s, w=0.3):
        s.layers=[]; s.w=w; s.g=0.0; s.tg=0.0
    def gate(s,t): return s.g*np.exp(-(t-s.tg)/2.0)
    def access(s,L,c,t):
        kc,Td=(0.2,INF) if L['sign']>0 else (0.9,10.0)
        a=((1-kc)+kc*(c==L['c']))*(np.exp(-(t-L['t'])/Td) if np.isfinite(Td) else 1.0)
        if L['sign']>0 and L['us']: a=a+s.gate(t)
        return a
    def V(s,c,t): return sum(s.access(L,c,t)*L['sign']*L['S'] for L in s.layers)
    def response(s,c,t): return float(np.clip(s.V(c,t),0,1))
    def session(s,c,t,n,us):
        sign=+1 if us else -1
        L=dict(sign=sign,c=c,t=t,S=0.0,us=us); s.layers.append(L); out=[]
        for i in range(n):
            v=s.V(c,t); out.append(float(np.clip(v,0,1)))
            target=1.0 if us else 0.0
            err=target-v
            # write only in the layer's own direction (append-only, never erase)
            if us and err>0: L['S']+=s.w*err/ max(s.access(L,c,t),1e-9)
            if (not us) and err<0: L['S']+=s.w*(-err)/ max(s.access(L,c,t),1e-9)
        return out
    def us_alone(s,c,t): s.g=s.gate(t)+1.0; s.tg=t
class RW:
    def __init__(s, a=0.3, ac=0.05):
        s.V=0.0; s.Vc={'A':0.,'B':0.,'C':0.}; s.a=a; s.ac=ac
    def response(s,c,t): return float(np.clip(s.V+s.Vc[c],0,1))
    def session(s,c,t,n,us):
        out=[]; lam=1.0 if us else 0.0
        for i in range(n):
            tot=s.V+s.Vc[c]; out.append(float(np.clip(tot,0,1)))
            s.V+=s.a*(lam-tot); s.Vc[c]+=s.ac*(lam-tot)
        return out
    def us_alone(s,c,t): s.Vc[c]+=s.ac*(1-s.Vc[c])*3   # 3 context-US pairings
def ntrials_to(curve,thr=0.8):
    idx=[i for i,v in enumerate(curve) if v>=thr]; return idx[0]+1 if idx else len(curve)+1
def run(M):
    r={}
    # 1 spontaneous recovery: acq A d0, ext A d1, test A d2 vs d31
    m=M(); m.session('A',0,10,True); m.session('A',1,20,False); r['SR: test after 1 d']=m.response('A',2); r['SR: test after 30 d']=m.response('A',31)
    # 2 renewal ABA / ABC / AAB / AAA control
    for lab,(ca,ce,ct) in {'Renewal AAA (control)':('A','A','A'),'Renewal ABA':('A','B','A'),'Renewal ABC':('A','B','C'),'Renewal AAB':('A','A','B')}.items():
        m=M(); m.session(ca,0,10,True); m.session(ce,1,20,False); r[lab]=m.response(ct,2)
    # 3 reinstatement: acq A, ext A, 2 US alone in A at d2, test A d3 vs no-US control
    m=M(); m.session('A',0,10,True); m.session('A',1,20,False); r['Reinstatement: no US']=m.response('A',3)
    m=M(); m.session('A',0,10,True); m.session('A',1,20,False); m.us_alone('A',2); r['Reinstatement: US alone']=m.response('A',3)
    # 4 rapid reacquisition: trials to 0.8 in original acq vs reacq after extinction (d5)
    m=M(); c0=m.session('A',0,10,True); m.session('A',1,20,False); c1=m.session('A',5,10,True)
    r['Acquisition: trials to 0.8 (original)']=ntrials_to(c0); r['Acquisition: trials to 0.8 (reacquisition)']=ntrials_to(c1)
    return r
def make_access(kc_exc, Td_exc, kc_inh, Td_inh):
    """Ablation: access model with chosen context weighting (kc) and drift time (Td, days)
    for excitatory (acquisition) and inhibitory (extinction) layers."""
    class A(Access):
        def access(s, L, c, t):
            kc, Td = (kc_exc, Td_exc) if L['sign'] > 0 else (kc_inh, Td_inh)
            a = ((1 - kc) + kc * (c == L['c'])) * (np.exp(-(t - L['t']) / Td) if np.isfinite(Td) else 1.0)
            if L['sign'] > 0 and L['us']: a = a + s.gate(t)
            return a
    return A

if __name__=='__main__':
    import pandas as pd
    INF = np.inf
    cols = {'Access asym (default)': Access,
            'Access sym ctx, no drift': make_access(0.5, INF, 0.5, INF),
            'Access asym ctx, no drift': make_access(0.2, INF, 0.9, INF),
            'Access sym ctx, both drift': make_access(0.5, 10.0, 0.5, 10.0),
            'Rescorla-Wagner': RW}
    T = pd.DataFrame({k: run(v) for k, v in cols.items()}).round(3)
    print(T.to_string()); T.to_csv('../results/extinction_results.csv')
