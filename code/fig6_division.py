"""Figure 6: inheritance of savings across cell division (access vs decaying), with division_generations.csv,
division_localization.csv and division_exhaustion.csv.
Run from code/: python fig6_division.py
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


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


import sys, importlib, copy, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


import models; importlib.reload(models); from models import *

DAY = 1440


def session(m, b=0, n=60):
    out = []
    for _ in range(n): out.append(m.pulse(b)); m.relax(1.0)
    return np.array(out)


def divide(m, share=0.5, localized=None, daughter='anterior'):
    if isinstance(m, PooledAccessModel):
        f = share if localized is None else (1.0 if daughter == localized else 0.0)
        for L in m.layers: L[1] *= f
        m.P_free = 1.0 - sum(L[1] for L in m.layers); m.G[:] = 0
    else:
        m.m1 *= share; m.m2 *= share


def naive_ptc(M): return pulses_to_criterion(session(M()))


def savings_after(M, n_div, period_days, **kw):
    m = M(); session(m); n0 = naive_ptc(M)
    for i in range(n_div): m.relax(period_days * DAY); divide(m, **kw)
    m.relax(1.0 * DAY)
    return 1 - pulses_to_criterion(session(m)) / n0


rows = []
for M, nm in [(PooledAccessModel, 'Access (pooled store)'), (lambda: DecayModel(tau2=3 * DAY), 'Decaying (tau2 = 3 d)')]:
    for per in [1, 3]:
        for g in range(0, 7):
            rows.append(dict(model=nm, period_d=per, generations=g, time_d=g * per + 1, savings=savings_after(M, g, per)))
D = pd.DataFrame(rows)

loc = []
for kw, lab in [(dict(), 'spread store, either daughter'),
                (dict(localized='anterior', daughter='anterior'), 'anterior store, anterior daughter'),
                (dict(localized='anterior', daughter='posterior'), 'anterior store, posterior daughter')]:
    loc.append(dict(case=lab, savings=round(savings_after(PooledAccessModel, 1, 1, **kw), 3)))
L = pd.DataFrame(loc)

ex = []
for ndiv in [0, 1, 2]:
    m = PooledAccessModel()
    for s in range(90): session(m, 0); m.relax(7 * DAY)
    for i in range(ndiv): divide(m)
    c = session(m, 1); ex.append(dict(divisions_after_exhaustion=ndiv, pool_free=round(m.P_free + (60 * 2e-4 if c[-1] < 0.5 else 0), 3), new_band_ptc=pulses_to_criterion(c)))
E_ = pd.DataFrame(ex)

import matplotlib.pyplot as plt
apply_figure_style()
CA = '#1f5fa8'; G = '#7a7a7a'
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 0.8, 0.8]))
for nm, col in [('Access (pooled store)', CA), ('Decaying (tau2 = 3 d)', G)]:
    for per, ls, mk in [(1, '-', 'o'), (3, '--', 's')]:
        d = D[(D.model == nm) & (D.period_d == per)]
        lab = f"{'Access' if 'Access' in nm else 'Decaying'}, divide every {per} d"
        ax[0].plot(d.time_d, d.savings, ls=ls, marker=mk, ms=3, color=col, lw=1.3, label=lab)
        ax[1].plot(d.generations, d.savings, ls=ls, marker=mk, ms=3, color=col, lw=1.3)
ax[0].set_xlabel('Days since training'); ax[0].set_ylabel('Savings'); ax[0].set_title('Plotted against time', loc='left', fontsize=7)
ax[0].legend(frameon=False, fontsize=5, loc='upper right')
ax[1].set_xlabel('Number of divisions'); ax[1].set_title('Access curves collapse on divisions', loc='left', fontsize=7)
ax[1].text(3.2, 0.45, 'access: 1 d and 3 d\ncurves overlap', fontsize=5.5, color=CA)
v = L.savings.values; ax[2].bar(range(3), v, color=[CA, CA, '#c9d8ee'], width=.65)
for i, x in enumerate(v): ax[2].text(i, x + 0.02, f'{x:.2f}', ha='center', fontsize=5.5)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(['spread', 'anterior store,\nanterior\ndaughter', 'anterior store,\nposterior\ndaughter'], fontsize=5)
ax[2].set_ylabel('Savings after 1 division'); ax[2].set_ylim(0, 0.8); ax[2].set_title('Store location picks the heir', loc='left', fontsize=7)
ax[3].bar(range(3), E_.new_band_ptc, color=['#c9d8ee', CA, CA], width=.65)
for i, x in enumerate(E_.new_band_ptc): ax[3].text(i, x + 1.5, str(x) if x <= 60 else '>60', ha='center', fontsize=5.5)
ax[3].set_xticks(range(3)); ax[3].set_xticklabels(['0', '1', '2']); ax[3].set_xlabel('Divisions after store filled')
ax[3].set_ylabel('Stimuli to habituate, new band'); ax[3].set_ylim(0, 70); ax[3].set_title('Division restores learning', loc='left', fontsize=7)
for a, l in zip(ax, 'abcd'): panel_letter(a, l)
fig.tight_layout(w_pad=1.0); fig.savefig('../results/fig6_division.png', dpi=300)

ax[1].set_title('Access tracks divisions', loc='left', fontsize=7)
ax[2].set_xticklabels(['spread', 'anterior\n→ anterior', 'anterior\n→ posterior'], fontsize=5.5); ax[2].set_xlabel('Store location → daughter')
ax[2].set_title('Store location picks heir', loc='left', fontsize=7)
fig.tight_layout(w_pad=1.2); fig.savefig('../results/fig6_division.png', dpi=300)

ax[2].set_xticklabels(['spread', 'ant.→\nant.', 'ant.→\npost.'], fontsize=5.5)
fig.savefig('../results/fig6_division.png', dpi=300)