"""pooled_exhaustion.csv: session at which the pooled store is exhausted (Figure 4d).
Run from code/: python make_pooled_exhaustion.py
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

os.makedirs('mem', exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models; importlib.reload(models)
from models import *

DAY = 1440

def session(m, b, n=60):
    out = []
    for _ in range(n): out.append(m.pulse(b)); m.relax(1.0)
    return np.array(out)

out = []
for n_prior in [0, 20, 60, 80, 84, 100]:
    m = PooledAccessModel()
    for s in range(n_prior): session(m, 0); m.relax(7*DAY)
    c1 = session(m, 1); m.relax(7*DAY); c2 = session(m, 1)
    out.append(dict(prior_sessions_band0=n_prior, pool_before_B=round(1-60*2e-4*n_prior, 3) if n_prior < 84 else 0.0,
                    B_naive_ptc=pulses_to_criterion(c1), B_retrain_ptc_7d=pulses_to_criterion(c2),
                    B_savings=round(1-pulses_to_criterion(c2)/pulses_to_criterion(c1), 3)))
X = pd.DataFrame(out)
print(X.to_string(index=False))
X.to_csv('../results/pooled_exhaustion.csv', index=False)