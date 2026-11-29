"""
Figure 1: access (store + keyed gate) vs two-timescale decaying memory.
Panels a-d use default parameters; panel e is the 6,000-set log-uniform sweep per model
(RNG seed 1; bounds below), panel f the long-interval savings of sets that pass at 7 d.

Sweep bounds (log-uniform, natural-log scale; time in minutes):
  Decaying: a1 [0.02, 0.5], a2 [0.005, 0.5], tau1 [1, 120], tau2 [60, 1e6], w1 [0.1, 3], w2 [0.1, 3]
  Access:   w [0.01, 0.3], c [0.02, 0.6], tau_g [1, 120]
A set is kept if P(contract) at the end of training < 0.2 and >= 3 stimuli to criterion; it
"passes" if recovery after 7 d > 0.9 and savings > 0.3.
Outputs (../results/): sweep_7d_decaying.csv, sweep_7d_access.csv (+ .npy), key_sweep.csv,
long_sweep.csv, fig1_memory_models.png.   Run from code/: python fig1_memory_models.py
"""
import os, sys, importlib, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import os
os.makedirs('../results', exist_ok=True)

import models; importlib.reload(models)
from models import *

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


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


res={}
for name,M in [('decay',DecayModel),('access',AccessModel)]:
    m=M(); c1=train(m); s=snapshot(m)
    naive=pulses_to_criterion(c1)
    rows=[]
    for gap in [60,6*60,24*60,3*24*60,7*24*60,30*24*60]:
        restore(m,s); m.relax(gap); c2=train(m)
        rows.append((gap, round(c2[0],3), pulses_to_criterion(c2)))
    keys={}
    for key in ['none','keyA','keyB']:
        restore(m,s); m.relax(7*24*60)
        if key=='keyA':
            for _ in range(3): m.pulse(0,0.2); m.relax(0.5)
        if key=='keyB':
            for _ in range(3): m.pulse(1,0.2); m.relax(0.5)
        keys[key]=round(m.pulse(0,1.0),3)
    res[name]=(naive,rows,keys, round(c1[-1],3))
    print(name,'naive ptc',naive,'end P',round(c1[-1],3)); print(' rows(gap,firstP,ptc)',rows); print(' keys',keys)

rng=np.random.default_rng(1)
def metrics(m, gap=7*24*60):
    c1=train(m); 
    if c1[-1]>0.2: return None
    n0=pulses_to_criterion(c1)
    if n0<3: return None
    m.relax(gap); c2=train(m)
    return c2[0], 1-pulses_to_criterion(c2)/n0
lu=lambda a,b: float(np.exp(rng.uniform(np.log(a),np.log(b))))
D=[];A=[]
for i in range(6000):
    m=DecayModel(a1=lu(.02,.5),a2=lu(.005,.5),tau1=lu(1,120),tau2=lu(60,1e6),w1=lu(.1,3),w2=lu(.1,3))
    r=metrics(m); 
    if r: D.append(r)
    m=AccessModel(w=lu(.01,.3),c=lu(.02,.6),tau_g=lu(1,120))
    r=metrics(m)
    if r: A.append(r)
D=np.array(D);A=np.array(A)
print(len(D),len(A))
for nm,X in [('D',D),('A',A)]:
    ok=(X[:,0]>0.9)&(X[:,1]>0.3)
    print(nm,'frac with recovery>0.9 & savings>0.3:',ok.mean().round(3),'n',ok.sum())
okr=D[:,0]>0.9; print('D max savings given recovery>0.9:',D[okr,1].max().round(3), 'A median savings', np.median(A[:,1]).round(3), 'A min recovery', A[:,0].min().round(3))
np.save('../results/D_sweep.npy',D); np.save('../results/A_sweep.npy',A)
pd_ = __import__('pandas'); pd_.DataFrame(D,columns=['recovery_7d','savings_7d']).to_csv('../results/sweep_7d_decaying.csv',index=False); pd_.DataFrame(A,columns=['recovery_7d','savings_7d']).to_csv('../results/sweep_7d_access.csv',index=False)

rng=np.random.default_rng(1)
def key_effect(make, gap=7*24*60):
    out=[]
    for trained in [True,False]:
        m=make()
        if trained:
            c1=train(m)
        m.relax(gap)
        for _ in range(3): m.pulse(0,0.2); m.relax(0.5)
        out.append(m.pulse(0,1.0))
    return out[1]-out[0]
rows=[]
for i in range(6000):
    pD=dict(a1=lu(.02,.5),a2=lu(.005,.5),tau1=lu(1,120),tau2=lu(60,1e6),w1=lu(.1,3),w2=lu(.1,3))
    pA=dict(w=lu(.01,.3),c=lu(.02,.6),tau_g=lu(1,120))
    for nm,M,p in [('D',DecayModel,pD),('A',AccessModel,pA)]:
        r=metrics(M(**p))
        if r and r[0]>0.9 and r[1]>0.3:
            rows.append((nm,key_effect(lambda: M(**p)), p.get('tau2',np.nan)))
import pandas as pd
df=pd.DataFrame(rows,columns=['model','key_effect','tau2'])
print(df.groupby('model').key_effect.describe().round(3))
print('D passing tau2 (days) quantiles:', (df[df.model=='D'].tau2/1440).quantile([.05,.5,.95]).round(1).tolist())
print('frac key_effect>0.2:', df.groupby('model').key_effect.apply(lambda x:(x>0.2).mean()).round(3).to_dict())
df.to_csv('../results/key_sweep.csv',index=False)

rng=np.random.default_rng(1)
long=[]
for i in range(6000):
    pD=dict(a1=lu(.02,.5),a2=lu(.005,.5),tau1=lu(1,120),tau2=lu(60,1e6),w1=lu(.1,3),w2=lu(.1,3))
    pA=dict(w=lu(.01,.3),c=lu(.02,.6),tau_g=lu(1,120))
    for nm,M,p in [('D',DecayModel,pD),('A',AccessModel,pA)]:
        r=metrics(M(**p))
        if r and r[0]>0.9 and r[1]>0.3:
            sv=[metrics(M(**p),gap=g*1440)[1] for g in (7,30,90)]
            long.append((nm,*sv))
L=pd.DataFrame(long,columns=['model','s7','s30','s90'])
print(L.groupby('model').median().round(3)); print(L.groupby('model').size())
L.to_csv('../results/long_sweep.csv',index=False)

import matplotlib.pyplot as plt, matplotlib as mpl
apply_figure_style()
CA='#1f5fa8'; CD='#9a9a9a'; CB='#d08c2a'
fig,axs=plt.subplots(2,3,figsize=(7.2,4.8))
# (a) access-model internals across train - 7 d rest - retrain
m=AccessModel(); P=[];S=[];G=[];x=[]
for i in range(60): P.append(m.pulse(0)); S.append(m.S[0]); G.append(m.G[0]); x.append(i); m.relax(1)
m.relax(7*1440)
for i in range(60): P.append(m.pulse(0)); S.append(m.S[0]); G.append(m.G[0]); x.append(70+i); m.relax(1)
ax=axs[0,0]; x=np.array(x)
for seg in [slice(0,60),slice(60,120)]:
    ax.plot(x[seg],np.array(S)[seg],color=CA,lw=1.6); ax.plot(x[seg],np.array(G)[seg],color=CA,lw=1,ls='--'); ax.plot(x[seg],np.array(P)[seg],color='k',lw=1)
ax.axvspan(60,70,color='0.92'); ax.text(65,0.5,'7 d\nrest',ha='center',va='center',fontsize=6)
ax.text(30,0.62,'store',color=CA,fontsize=6); ax.text(8,0.2,'gate',color=CA,fontsize=6); ax.text(35,0.13,'P(contract)',fontsize=6)
ax.set_xticks([0,30,60,70,100,130]); ax.set_xticklabels(['0','30','60','0','30','60'])
ax.set_xlabel('Stimulus number'); ax.set_ylabel('Level'); ax.set_title('Store persists; only access closes',loc='left')
# (b) habituation curves first vs retrain after 7 d
ax=axs[0,1]
for nm,M,col in [('Decaying memory',DecayModel,CD),('Access model',AccessModel,CA)]:
    m=M(); c1=train(m); m.relax(7*1440); c2=train(m)
    ax.plot(np.arange(1,61),c1,color=col,lw=1,ls=':'); ax.plot(np.arange(1,61),c2,color=col,lw=1.6,label=nm)
ax.text(28,0.7,'dotted: first session\nsolid: retrained after 7 d',fontsize=6)
ax.set_xlabel('Stimulus number'); ax.set_ylabel('P(contract)'); ax.set_title('Savings after 7 d only with access',loc='left'); ax.legend(frameon=False,fontsize=6,loc='lower left')
# (c) savings vs retention interval
ax=axs[0,2]; gaps=np.logspace(np.log10(60),np.log10(90*1440),25)
for nm,M,col in [('Decaying memory',DecayModel,CD),('Access model',AccessModel,CA)]:
    sv=[]
    for g in gaps:
        m=M(); c1=train(m); n0=pulses_to_criterion(c1); m.relax(g); sv.append(1-pulses_to_criterion(train(m))/n0)
    ax.plot(gaps/1440,sv,color=col,lw=1.6,label=nm)
ax.set_xscale('log'); ax.set_xticks([0.1,1,10,90]); ax.set_xticklabels(['0.1','1','10','90'])
ax.set_xlabel('Retention interval (days)'); ax.set_ylabel('Savings'); ax.set_title('Decaying savings vanish; access savings do not',loc='left',fontsize=7)
ax.legend(frameon=False,fontsize=6)
# (d) key reinstatement
ax=axs[1,0]; labs=['no key','key A\n(trained band)','key B\n(other band)']
for j,(nm,v,col) in enumerate([('Decaying memory',res['decay'][2],CD),('Access model',res['access'][2],CA)]):
    vals=[v['none'],v['keyA'],v['keyB']]
    ax.bar(np.arange(3)+(j-0.5)*0.36,vals,0.34,color=col,label=nm)
ax.set_xticks(range(3)); ax.set_xticklabels(labs,fontsize=6); ax.set_ylabel('P(contract) to probe'); ax.set_ylim(0,1.1)
ax.set_title('Only the matching key reopens memory',loc='left',fontsize=7); ax.legend(frameon=False,fontsize=6,loc='lower left')
# (e) parameter sweep recovery vs savings
ax=axs[1,1]
ax.scatter(D[:,0],D[:,1],s=3,color=CD,alpha=.35,lw=0,label=f'Decaying memory (n={len(D)})')
ax.scatter(A[:,0],A[:,1],s=3,color=CA,alpha=.35,lw=0,label=f'Access model (n={len(A)})')
ax.axvline(0.9,color='k',lw=.5,ls=':'); ax.axhline(0.3,color='k',lw=.5,ls=':')
ax.set_xlabel('Recovery after 7 d (P, first stimulus)'); ax.set_ylabel('Savings after 7 d')
ax.set_title('Full recovery + savings: access region',loc='left',fontsize=7); ax.legend(frameon=False,fontsize=5.5,loc='lower left',markerscale=3)
# (f) long-interval savings of the mimic sets
ax=axs[1,2]
for nm,col,lab in [('D',CD,'Decaying memory\n(only sets that pass at 7 d)'),('A',CA,'Access model')]:
    sub=L[L.model==nm][['s7','s30','s90']].values
    med=np.median(sub,0); q=np.percentile(sub,[25,75],0)
    ax.plot([7,30,90],med,'o-',color=col,lw=1.6,ms=3,label=lab); ax.fill_between([7,30,90],q[0],q[1],color=col,alpha=.2,lw=0)
ax.set_xscale('log'); ax.set_xticks([7,30,90]); ax.set_xticklabels(['7','30','90'])
ax.set_xlabel('Retention interval (days)'); ax.set_ylabel('Savings (median, IQR)'); ax.set_title('Decaying mimics fail at longer intervals',loc='left',fontsize=7)
ax.legend(frameon=False,fontsize=5.5)
for a,l in zip(axs.flat,'abcdef'): panel_letter(a,l)
fig.tight_layout(); fig.savefig('../results/fig1_memory_models.png',dpi=300); print('saved')

ax=axs[0,0]
for t in list(ax.texts):
    if t.get_text() in ('store','gate'): t.remove()
ax.text(22,0.88,'store (S)',color=CA,fontsize=6); ax.text(20,0.6,'gate (G)',color=CA,fontsize=6)
for t in list(ax.texts):
    if t.get_text()=='P(contract)': t.set_position((12,0.08))
axs[0,1].legend(frameon=False,fontsize=6,loc='center right',bbox_to_anchor=(1,0.42))
axs[1,0].legend(frameon=False,fontsize=6,loc='upper center',bbox_to_anchor=(0.5,1.0),ncol=2); axs[1,0].set_ylim(0,1.25)
lg=axs[1,1].legend(frameon=False,fontsize=5.5,loc='lower left',markerscale=3)
for h in lg.legend_handles: h.set_alpha(1)
fig.savefig('../results/fig1_memory_models.png',dpi=300)

ax=axs[0,0]
for t in ax.texts:
    if t.get_text()=='store (S)': t.set_position((28,0.82))
axs[1,0].set_yticks([0,0.2,0.4,0.6,0.8,1.0])
fig.savefig('../results/fig1_memory_models.png',dpi=300)

for t in axs[0,0].texts:
    if t.get_text()=='store (S)': t.set_position((42,0.88))
fig.savefig('../results/fig1_memory_models.png',dpi=300)

for t in axs[0,0].texts:
    if t.get_text()=='store (S)': t.set_position((38,0.79))
fig.savefig('../results/fig1_memory_models.png',dpi=300)
