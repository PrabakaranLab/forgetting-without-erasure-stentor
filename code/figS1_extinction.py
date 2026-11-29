"""Figure S1: extinction phenomena (spontaneous recovery, renewal, reinstatement) in the access model vs
Rescorla-Wagner. Reads ../results/extinction_results.csv written by extinction.py (run that first).
Run from code/: python figS1_extinction.py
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


import pandas as pd, numpy as np, matplotlib.pyplot as plt

T = pd.read_csv('../results/extinction_results.csv', index_col=0)
apply_figure_style()
rows = [('SR: test after 30 d', 'Spontaneous\nrecovery (30 d)'),
        ('Renewal ABA', 'Renewal\nABA'),
        ('Renewal ABC', 'Renewal\nABC'),
        ('Renewal AAB', 'Renewal\nAAB'),
        ('Reinstatement: US alone', 'Reinstatement\n(US alone)')]
ctrl = {'SR: test after 30 d': 'SR: test after 1 d',
        'Renewal ABA': 'Renewal AAA (control)',
        'Renewal ABC': 'Renewal AAA (control)',
        'Renewal AAB': 'Renewal AAA (control)',
        'Reinstatement: US alone': 'Reinstatement: no US'}
series = [('Access asym (default)', 'Access model, Bouton asymmetry', '#1f5fa8'),
          ('Access sym ctx, no drift', 'Access model, no asymmetry', '#6fa3d8'),
          ('Rescorla-Wagner', 'Rescorla–Wagner (unlearning)', '#9a9a9a')]
fig, ax = plt.subplots(figsize=(6.0, 2.6))
x = np.arange(len(rows))
wd = 0.26
for j, (col, lab, c) in enumerate(series):
    v = [T.loc[r, col] for r, _ in rows]
    cv = [T.loc[ctrl[r], col] for r, _ in rows]
    ax.bar(x + (j - 1) * wd, v, wd, color=c, label=lab)
    ax.scatter(x + (j - 1) * wd, cv, marker='_', s=60, color='k', lw=1.2, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels([l for _, l in rows], fontsize=6)
ax.set_ylabel('Conditioned response at test')
ax.set_ylim(0, 1.12)
ax.set_title('Return of extinguished responding needs an unerased acquisition record', loc='left', fontsize=7)
ax.legend(frameon=False, fontsize=5.5, loc='upper right', ncol=3, bbox_to_anchor=(1, 1.02))
ax.text(4.45, 0.96, '— control test', fontsize=5.5, ha='right')
fig.tight_layout()

ax.set_title('An unerased acquisition record gives strong return of extinguished responding', loc='left', fontsize=7)
fig.savefig('../results/fig5_extinction.png', dpi=300)
print('ok')