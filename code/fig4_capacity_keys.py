"""Figure 4: savings, key suppression and capacity of the access models vs the published Eckert et al. models
(matched protocols), plus matched_savings.csv and the pooled-store tables.
Run from code/: python fig4_capacity_keys.py
"""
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


def set_frame(ax, style="open"):
    show = {"open": (False, False, True, True),
            "boxed": (True, True, True, True),
            "none": (False, False, False, False)}[style]
    for side, vis in zip(("top", "right", "bottom", "left"), show):
        ax.spines[side].set_visible(vis)
        if vis:
            ax.spines[side].set_linewidth(0.6)
    ax.tick_params(direction="out", length=0 if style == "none" else 3, width=0.6)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


import sys, importlib, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


import models; importlib.reload(models)
from models import *

import ast, re
from scipy.integrate import solve_ivp

DAY = 1440

def session(m, b, n=60):
    out = []
    for _ in range(n): out.append(m.pulse(b)); m.relax(1.0)
    return np.array(out)

# Protocol 1: three episodes in three bands, then band-specific keys 7 d later
import copy
m = PooledAccessModel()
for b in range(3): session(m, b); m.relax(2*DAY)
m.relax(7*DAY)
tab1 = []
for b in range(3):
    for kb in range(3):
        mm = copy.deepcopy(m)
        for _ in range(3): mm.pulse(kb, 0.2); mm.relax(0.5)
        tab1.append(dict(probe_band=b, key_band=kb, P=round(mm.pulse(b, 1.0), 3)))
T1 = pd.DataFrame(tab1).pivot(index='probe_band', columns='key_band', values='P')

# Protocol 2: repeated weekly sessions in band 0 until pool exhausted
m = PooledAccessModel(); rows = []
for s in range(110):
    c = session(m, 0)
    rows.append(dict(session=s+1, ptc=pulses_to_criterion(c), first_P=round(c[0],3), pool_free=round(m.P_free,4), n_layers=len(m.layers)))
    m.relax(7*DAY)
R = pd.DataFrame(rows)

# Exhaustion with new band
out = []
for n_prior in [0, 20, 60, 80, 84, 100]:
    m = PooledAccessModel()
    for s in range(n_prior): session(m, 0); m.relax(7*DAY)
    c1 = session(m, 1); m.relax(7*DAY); c2 = session(m, 1)
    out.append(dict(prior_sessions_band0=n_prior, pool_before_B=round(1-60*2e-4*n_prior,3) if n_prior<84 else 0.0,
                    B_naive_ptc=pulses_to_criterion(c1), B_retrain_ptc_7d=pulses_to_criterion(c2),
                    B_savings=round(1-pulses_to_criterion(c2)/pulses_to_criterion(c1),3)))
X = pd.DataFrame(out)

# Eckert models
def f_ff(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, I1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, I2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]
def f_fb(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, R1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, R2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]

MODELS = {
    'CIFF': dict(f=f_ff, p=[0.023,34.44,17.7071,0.038241,57.9236,1.39117,0.000534,0.016011,14.3342,4.33609,0.001471,26.1702,45.9986,0.79082], T=15, S=10),
    'CNF':  dict(f=f_fb, p=[0.230081,33.9724,0.0490086,0.0211482,7.74146,18.194,0.000690869,0.0373467,15.9387,1.0256,0.000423467,7.50814,22.3856,1.14693], T=10, S=15)
}
Ton = 1.1111111111111112

def seg_e(m, X, S, dur, dense=False):
    sol = solve_ivp(lambda t,x: m['f'](x,S,*m['p']), (0,dur), X,
                    method='Radau' if S==0 else 'LSODA', rtol=1e-6, atol=1e-10,
                    t_eval=np.linspace(0,dur,40) if dense else None)
    y = np.clip(sol.y[:,-1], 0, 1)
    return y, (sol.y[5].max() if dense else None)

def pulse_e(m, X, S=None):
    S = m['S'] if S is None else S
    X, a = seg_e(m, X, S, Ton, True)
    X, b = seg_e(m, X, 0, m['T']-Ton, True)
    return X, max(a, b)

def train_e(m, X, n):
    pk = []
    for _ in range(n): X, p = pulse_e(m, X); pk.append(p)
    return X, np.array(pk)

def rest_e(m, X, g):
    left = g
    while left > 0:
        d = min(left, 1e4); X, _ = seg_e(m, X, 0, d); left -= d
    return X

def run_eckert(name):
    m = MODELS[name]
    Xh, pk = train_e(m, np.zeros(6), 200)
    gs = np.logspace(0, 6, 25); pr = []; rt = None
    for g in gs:
        _, p = pulse_e(m, rest_e(m, Xh, g))
        pr.append(p/pk[0])
        if pr[-1] >= 0.95: rt = float(g); break
    if rt is None: rt = float(g)
    rinf = pk[-1]
    rows = []
    for k in [1, 3, 10, 30, 100]:
        _, pk2 = train_e(m, rest_e(m, Xh, k*rt), 12)
        rows.append([k, float(pk2[0]/pk[0]), float(1-np.sum(pk2[:10]-rinf)/np.sum(pk[:10]-rinf))])
    keys = {}
    for k in [10, 100]:
        for frac in [0.1, 0.02]:
            vals = []
            for Xs in [rest_e(m, Xh, k*rt), np.zeros(6)]:
                X = Xs.copy()
                for _ in range(3): X, _ = pulse_e(m, X, S=frac*m['S'])
                _, p = pulse_e(m, X); vals.append(p)
            keys[f'{k}xrt_S{frac}'] = float(1 - vals[0]/vals[1])
    return np.array(rows), keys

E = {}
for name in ['CIFF', 'CNF']:
    rows, keys = run_eckert(name)
    E[name] = (rows, keys)

# matched function for own models
lu = lambda a, b: float(np.exp(np.random.uniform(np.log(a), np.log(b))))

def matched(make):
    m = make(); c1 = train(m, n=200); s = snapshot(m); rinf = c1[-1]
    gs = np.logspace(0, 6, 121); rt = None
    for g in gs:
        restore(m, s); m.relax(g)
        if m.pulse(0) >= 0.95: rt = g; break
    rows = []
    for k in [1, 3, 10, 30, 100]:
        restore(m, s); m.relax(k*rt); c2 = train(m, n=12)
        rows.append([k, round(c2[0]/c1[0], 3), round(1-np.sum(c2[:10]-rinf)/np.sum(c1[:10]-rinf), 3)])
    keys = {}
    for k in [10, 100]:
        v = []
        for trained in [1, 0]:
            restore(m, s) if trained else None
            mm = m if trained else make()
            mm.relax(k*rt)
            for _ in range(3): mm.pulse(0, 0.2); mm.relax(0.5)
            v.append(mm.pulse(0, 1.0))
        keys[f'{k}xrt'] = round(1-v[0]/v[1], 3)
    return rt, rows, keys

mine = {nm: matched(mk) for nm, mk in [('single', AccessModel), ('pooled', PooledAccessModel), ('decay', DecayModel)]}

import matplotlib.pyplot as plt, matplotlib as mpl
apply_figure_style()
CA='#1f5fa8'; CA2='#6fa3d8'; G1='#9a9a9a'; G2='#5e5e5e'; G3='#c4c4c4'
fig,ax=plt.subplots(1,4,figsize=(7.4,2.4),gridspec_kw=dict(width_ratios=[1.25,1,0.95,1.05]))
series=[('Eckert CIFF (published params)',E['CIFF'][0][:,[0,2]],G2,'s'),('Eckert CNF (published params)',E['CNF'][0][:,[0,2]],G1,'^'),
        ('Decaying, own reimpl.',np.array(mine['decay'][1])[:,[0,2]],G3,'o'),
        ('Access, single store',np.array(mine['single'][1])[:,[0,2]],CA,'o'),('Access, pooled store',np.array(mine['pooled'][1])[:,[0,2]],CA2,'D')]
for lab,d,col,mk in series: ax[0].plot(d[:,0],np.clip(d[:,1],0,None),marker=mk,ms=3,color=col,lw=1.4,label=lab)
ax[0].set_xscale('log'); ax[0].set_xticks([1,3,10,30,100]); ax[0].set_xticklabels(['1','3','10','30','100'])
ax[0].set_xlabel('Rest (multiples of recovery time)'); ax[0].set_ylabel('Savings (first 10 stimuli)')
ax[0].set_title('Only access models keep savings',loc='left'); ax[0].legend(frameon=False,fontsize=5,loc='center right',bbox_to_anchor=(1.0,0.4))
ax[0].set_ylim(-0.03,0.8)
# key effects
labs=['Eckert\nCIFF','Eckert\nCNF','Decaying\n(own)','Access\nsingle','Access\npooled']
vals=[E['CIFF'][1]['10xrt_S0.1'],E['CNF'][1]['10xrt_S0.1'],mine['decay'][2]['10xrt'],mine['single'][2]['10xrt'],mine['pooled'][2]['10xrt']]
ax[1].bar(range(5),np.clip(vals,0,None),color=[G2,G1,G3,CA,CA2],width=.7)
for i,v in enumerate(vals): ax[1].text(i,max(v,0)+0.02,f'{max(v,0):.2f}',ha='center',fontsize=5.5)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(labs,fontsize=5.5); ax[1].set_ylim(0,0.85)
ax[1].set_ylabel('Key-induced suppression'); ax[1].set_title('Key reinstates only stored access',loc='left',fontsize=7)
# band x key heatmap
T1v=T1.values; im=ax[2].imshow(T1v,cmap='Blues_r',vmin=0,vmax=1)
for i in range(3):
    for j in range(3): ax[2].text(j,i,f'{T1v[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if T1v[i,j]<0.7 else 'k')
ax[2].set_xticks(range(3)); ax[2].set_yticks(range(3)); ax[2].set_xticklabels(['A','B','C']); ax[2].set_yticklabels(['A','B','C'])
ax[2].set_xlabel('Key band'); ax[2].set_ylabel('Probed episode band'); ax[2].set_title('Each key opens its own layer',loc='left',fontsize=7)
ax[2].text(1,3.05,'P(contract) after key, 7 d',ha='center',fontsize=5.5,transform=ax[2].transData)
# exhaustion
ax[3].plot(X.prior_sessions_band0,X.B_naive_ptc,'o-',color=CA,ms=3,lw=1.4,label='new band B: pulses to habituate')
ax[3].axvline(1/(60*2e-4),color='0.5',lw=.6,ls=':'); ax[3].text(1/(60*2e-4)-2,40,'pool\nexhausted',fontsize=5.5,ha='right')
ax[3].set_xlabel('Prior sessions in band A'); ax[3].set_ylabel('Stimuli to habituate (band B)')
ax[3].set_title('Full store blocks new learning',loc='left',fontsize=7); ax[3].set_ylim(0,66)
ax[3].text(2,8,'old band-A record intact',fontsize=5.5,color=CA)
for a,l in zip(ax,'abcd'): panel_letter(a,l)
fig.tight_layout(w_pad=1.2); fig.savefig('../results/fig3_eckert_capacity.png',dpi=300)

ax[0].set_title('Savings persist only with access',loc='left',fontsize=7)
ax[1].set_xticklabels(['CIFF','CNF','Decay\n(own)','Access\n1 store','Access\npooled'],fontsize=5.5)
ax[1].set_title('Key effect at 10× recovery time',loc='left',fontsize=7)
for t in list(ax[2].texts):
    if t.get_text().startswith('P(contract)'): t.remove()
ax[2].set_title('Keys are band-specific',loc='left',fontsize=7)
for t in list(ax[3].texts):
    if 'record' in t.get_text(): t.remove()
ax[3].set_ylabel('Stimuli to habituate, new band')
fig.tight_layout(w_pad=2.0)

ax[1].set_xticklabels(['CIFF','CNF','Decay','Acc.','Acc.\npool'],fontsize=5.5)
fig.savefig('../results/fig3_eckert_capacity.png',dpi=300)