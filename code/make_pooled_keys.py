"""pooled_keys.csv: band specificity of keys in the pooled store (Figure 4c).
Run from code/: python make_pooled_keys.py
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


import sys, importlib, numpy as np, pandas as pd
import shutil, os

# Copy models.py to mem/ directory
os.makedirs('mem', exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import models; importlib.reload(models)
from models import *

DAY=1440

def session(m,b,n=60):
    out=[]
    for _ in range(n): out.append(m.pulse(b)); m.relax(1.0)
    return np.array(out)

import copy
# Protocol 1: three episodes in three bands, then band-specific keys 7 d later
m=PooledAccessModel()
for b in range(3): session(m,b); m.relax(2*DAY)
m.relax(7*DAY)
tab1=[]
for b in range(3):
    for kb in range(3):
        mm=copy.deepcopy(m)
        for _ in range(3): mm.pulse(kb,0.2); mm.relax(0.5)
        tab1.append(dict(probe_band=b,key_band=kb,P=round(mm.pulse(b,1.0),3)))
T1=pd.DataFrame(tab1).pivot(index='probe_band',columns='key_band',values='P')
T1.to_csv('../results/pooled_keys.csv')