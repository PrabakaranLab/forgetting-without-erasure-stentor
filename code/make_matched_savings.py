"""matched_savings.csv: savings and key suppression of Eckert CIFF/CNF, the decaying model and both access models under matched protocols (Figure 4a,b).
Run from code/: python make_matched_savings.py
"""
import shutil
import os
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs('../results', exist_ok=True)
# skill:figure-style kernel.py (auto-injected on skill load)
META_GREY = "#888888"


def apply_figure_style(*, frame="open", font=None, sizes=(8, 7, 6), grid=False):
    import matplotlib as mpl
    if frame not in ("open", "boxed", "none"):
        raise ValueError(f"frame must be 'open'|'boxed'|'none', got {frame!r}")

    try:
        import os, sys, glob, matplotlib.font_manager as fm
        fdir = os.path.join(os.environ.get("CONDA_PREFIX") or sys.prefix, "fonts")
        if os.path.isdir(fdir):
            known = {f.fname for f in fm.fontManager.ttflist}
            for f in glob.glob(os.path.join(fdir, "*.ttf")):
                if f not in known:
                    fm.fontManager.addfont(f)
    except Exception:
        pass
    base, secondary, tick = sizes
    boxed = (frame == "boxed")
    rc = {
        "font.family": "sans-serif",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid),
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelweight": "normal",
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


import sys, importlib, numpy as np, pandas as pd
sys.path.insert(0, '.')
import models
importlib.reload(models)
from models import *

def train(model, n=60, isi=1.0, b=0, u=1.0):
    out = []
    for i in range(n):
        out.append(model.pulse(b, u)); model.relax(isi)
    return np.array(out)

def pulses_to_criterion(curve, crit=0.5):
    idx = np.where(curve < crit)[0]
    return idx[0] + 1 if len(idx) else len(curve) + 1

import copy

def snapshot(m):
    return copy.deepcopy(m.__dict__)

def restore(m, s):
    m.__dict__.clear()
    m.__dict__.update(copy.deepcopy(s))

def matched(make):
    m=make(); c1=train(m,n=200); s=snapshot(m); rinf=c1[-1]
    gs=np.logspace(0,6,121); rt=None
    for g in gs:
        restore(m,s); m.relax(g)
        if m.pulse(0)>=0.95: rt=g; break
    rows=[]
    for k in [1,3,10,30,100]:
        restore(m,s); m.relax(k*rt); c2=train(m,n=12)
        rows.append([k, round(c2[0]/c1[0],3), round(1-np.sum(c2[:10]-rinf)/np.sum(c1[:10]-rinf),3)])
    keys={}
    for k in [10,100]:
        v=[]
        for trained in [1,0]:
            restore(m,s) if trained else None
            mm=m if trained else make()
            mm.relax(k*rt)
            for _ in range(3): mm.pulse(0,0.2); mm.relax(0.5)
            v.append(mm.pulse(0,1.0))
        keys[f'{k}xrt']=round(1-v[0]/v[1],3)
    return rt,rows,keys

mine={nm:matched(mk) for nm,mk in [('single',AccessModel),('pooled',PooledAccessModel),('decay',DecayModel)]}

import ast, re
from scipy.integrate import solve_ivp

def f_ff(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, I1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, I2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]
def f_fb(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, R1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, R2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]
M_eck={'CIFF':dict(f=f_ff,p=[0.023,34.44,17.7071,0.038241,57.9236,1.39117,0.000534,0.016011,14.3342,4.33609,0.001471,26.1702,45.9986,0.79082],T=15,S=10),
   'CNF':dict(f=f_fb,p=[0.230081,33.9724,0.0490086,0.0211482,7.74146,18.194,0.000690869,0.0373467,15.9387,1.0256,0.000423467,7.50814,22.3856,1.14693],T=10,S=15)}
Ton=1.1111111111111112
def seg(m,X,S,dur,dense=False):
    sol=solve_ivp(lambda t,x:m['f'](x,S,*m['p']),(0,dur),X,method='Radau' if S==0 else 'LSODA',rtol=1e-6,atol=1e-10,
                  t_eval=np.linspace(0,dur,40) if dense else None)
    y=np.clip(sol.y[:,-1],0,1); return y,(sol.y[5].max() if dense else None)
def pulse_eck(m,X,S=None):
    S=m['S'] if S is None else S
    X,a=seg(m,X,S,Ton,True); X,b=seg(m,X,0,m['T']-Ton,True); return X,max(a,b)
def train_eck(m,X,n):
    pk=[]
    for _ in range(n): X,p=pulse_eck(m,X); pk.append(p)
    return X,np.array(pk)
def rest_eck(m,X,g):
    left=g
    while left>0:
        d=min(left,1e4); X,_=seg(m,X,0,d); left-=d
    return X

E={}
for name, m in M_eck.items():
    Xh,pk=train_eck(m,np.zeros(6),200)
    gs=np.logspace(0,6,25); pr=[]; rt=float('nan')
    for g in gs:
        _,p=pulse_eck(m,rest_eck(m,Xh,g)); pr.append(p/pk[0])
        if pr[-1]>=0.95: rt=float(g); break
    rows=[]
    for k in [1,3,10,30,100]:
        _,pk2=train_eck(m,rest_eck(m,Xh,k*rt),12)
        rinf=pk[-1]
        rows.append([k,float(pk2[0]/pk[0]),float(1-np.sum(pk2[:10]-rinf)/np.sum(pk[:10]-rinf))])
    keys={}
    for k in [10,100]:
        for frac in [0.1,0.02]:
            vals=[]
            for Xs in [rest_eck(m,Xh,k*rt),np.zeros(6)]:
                X=Xs.copy()
                for _ in range(3): X,_=pulse_eck(m,X,S=frac*m['S'])
                _,p=pulse_eck(m,X); vals.append(p)
            keys[f'{k}xrt_S{frac}']=float(1-vals[0]/vals[1])
    E[name]={'rows': rows, 'keys': keys}

pd.DataFrame([dict(model=m_, k_rt=r[0], recovery=r[1], savings=r[2]) for m_,(rows,keys) in [('Eckert CIFF',(E['CIFF']['rows'],0)),('Eckert CNF',(E['CNF']['rows'],0))]+[(n,(mine[n][1],0)) for n in mine] for r in rows]).to_csv('../results/matched_savings.csv',index=False)
print('ok')