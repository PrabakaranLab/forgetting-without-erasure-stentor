"""division_exhaustion.csv: learning restored by division after store exhaustion (Figure 6d).
Run from code/: python make_division_exhaustion.py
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


import sys, importlib, copy, numpy as np, pandas as pd
import os, shutil

os.makedirs('mem', exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import models; importlib.reload(models); from models import *

DAY=1440

def session(m,b=0,n=60):
    out=[]
    for _ in range(n): out.append(m.pulse(b)); m.relax(1.0)
    return np.array(out)

def divide(m, share=0.5, localized=None, daughter='anterior'):
    if isinstance(m,PooledAccessModel):
        f = share if localized is None else (1.0 if daughter==localized else 0.0)
        for L in m.layers: L[1]*=f
        m.P_free = 1.0 - sum(L[1] for L in m.layers); m.G[:]=0
    else:
        m.m1*=share; m.m2*=share

def naive_ptc(M): return pulses_to_criterion(session(M()))

def savings_after(M, n_div, period_days, **kw):
    m=M(); session(m); n0=naive_ptc(M)
    for i in range(n_div): m.relax(period_days*DAY); divide(m,**kw)
    m.relax(1.0*DAY)
    return 1-pulses_to_criterion(session(m))/n0

ex=[]
for ndiv in [0,1,2]:
    m=PooledAccessModel()
    for s in range(90): session(m,0); m.relax(7*DAY)
    for i in range(ndiv): divide(m)
    c=session(m,1); ex.append(dict(divisions_after_exhaustion=ndiv,pool_free=round(m.P_free+ (60*2e-4 if c[-1]<0.5 else 0),3),new_band_ptc=pulses_to_criterion(c)))
E_=pd.DataFrame(ex); print(E_.to_string(index=False))
E_.to_csv('../results/division_exhaustion.csv',index=False)