"""Figure 3: stochastic two-state single-cell models fitted to text-reported S. coeruleus results.
Reads the three final fits in ../data/fits/fit_{A,A2,D}_local_v3.json; recomputes the single-cell
validations (step detection, dwell CVs, division regression) shown in the figure.
Run from code/: python fig3_switching_fit.py   -> ../results/fig_switching_fit.png
"""
import sys, json, importlib, pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.lines
import os
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
os.makedirs('../results', exist_ok=True)


import stochastic_models as sm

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


apply_figure_style(sizes=(8, 7, 6))

colA2 = '#1f5fa8'; colA = '#8fb3dc'; colD = '#c46a1a'; grey = META_GREY

best = {m: sm.theta_to_p(json.load(open(f))['theta'], m)
        for m, f in [('A', '../data/fits/fit_A_local_v3.json'),
                     ('A2', '../data/fits/fit_A2_local_v3.json'),
                     ('D', '../data/fits/fit_D_local_v3.json')]}

outs = {}
summ = {}
n_targets = len(sm.TARGETS)

import pandas as pd
tmap = {'T23_hab_half': 'T23', 'T24_hab_plateau': 'T24', 'T31_rec_half': 'T31',
        'T32_rec_plateau': 'T32', 'T07_frac_recovered_15min': 'T07', 'T06_p21_train': 'T06',
        'T09_p12_low_over_high': 'T09', 'T10_vh_slowdown': 'T10', 'T12_vh_dwell_cv': 'T12',
        'T02_dwell_cv': 'T02', 'T13_fracH_2p5min': 'T13', 'T14_time_ratio': 'T14',
        'T15_stim_ratio': 'T15', 'T40_savings_ratio': 'T40'}

rows = []
for m in ['A', 'A2', 'D']:
    p = best[m]
    o = sm.predict(m, p)
    r = sm.residuals(o)
    outs[m] = o
    chi = sum(v * v for v in r.values())
    k = len(sm.BOUNDS[m])
    aic = chi + 2 * k
    bic = chi + k * np.log(n_targets)
    summ[m] = dict(chi2=chi, k=k, AIC=aic, BIC=bic)
    for key, val, sig, kind in sm.TARGETS:
        tv = o['T02_geom_cv'] if kind == 'geom' else val
        rows.append(dict(model=m, row_type='target', name=key, target_id=tmap[key],
                         target_value=tv, sigma=sig, objective_form=kind,
                         prediction=float(o[key]), standardized_residual=r[key]))

fr = pd.DataFrame(rows)
labs = [tmap[k] for k, *_ in sm.TARGETS]
y = np.arange(len(labs))

# Validation data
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

V = {}
for m in ['A', 'A2', 'D']:
    rng = np.random.default_rng(23)
    v = validations(m, best[m], rng, n_sets=50)
    sl, ic, r2, par, prog = sm.division_regression(m, best[m], rng, n_cells=300)
    v.update(div_slope=sl, div_icpt=ic, div_r2=r2, div_par=par, div_prog=prog)
    DT, KF, KB, idx, _ = sm.run_drive(m, best[m], sm.pulses(0, 120, 1.0, best[m]['u_VH']), 120.0, u_test=best[m]['u_VH'])
    st, c, _ = sm.simulate_cells(DT, KF, KB, idx, best[m]['P1'], best[m]['P2'], 2000, rng)
    v['vh_switch'] = np.array([np.argmax(~r) if (~r).any() else -1 for r in st])
    V[m] = v

# Key after division
def key_after_div(m, p, ndiv, n_train=120, u_key=0.3, n_key=10):
    rest = ndiv * 24 * 60 + 24 * 60
    ev = [(n_train - 1 + k * 24 * 60, 0.5) for k in range(1, ndiv + 1)]
    t0 = n_train - 1 + rest
    stim = sm.pulses(0, n_train, 1.0, 1.0) + sm.pulses(t0, n_key, 1.0, u_key) + sm.pulses(t0 + n_key, 1, 1.0, 1.0)
    DT, KF, KB, idx, _ = sm.run_drive(m, p, stim, t0 + n_key + 2, u_test=1.0, events=ev)
    return sm.p_contract(sm.master(DT, KF, KB), idx, p['P1'], p['P2'])[-1]

nd = np.arange(7)
KD = {m: np.array([key_after_div(m, best[m], n) for n in range(7)]) for m in ['A', 'A2', 'D']}

delays_h = np.array([0.25, 0.5, 1, 2, 4, 6, 12, 24, 48, 96, 168])
R = {}
tdiv_grid = np.array([6, 12, 18, 24, 36, 48, 60, 72, 96])
for m in ['A', 'A2', 'D']:
    p = best[m]
    sav, first = sm.savings_vs_delay(m, p, delays_h * 60)
    R[m] = dict(sav=sav, first=first,
                key_tr=sm.key_reinstatement(m, p),
                key_nv=sm.key_reinstatement(m, p, trained=False),
                nokey_tr=sm.key_reinstatement(m, p, key=False),
                key_tr_7d=sm.key_reinstatement(m, p, rest=7 * 24 * 60),
                div={T: sm.savings_with_division(m, p, T * 60, tdiv_grid * 60) for T in (12, 24)},
                nodiv=sm.savings_with_division(m, p, 1e9, tdiv_grid * 60))
R['key_div'] = KD

# Simulation data for panel b
m = 'A2'; p = best[m]
DT, KF, KB, idx, _ = sm.run_drive(m, p, sm.pulses(0, 60, 1.0, 1.0), 60.0)
stS, cS, _ = sm.simulate_cells(DT, KF, KB, idx, p['P1'], p['P2'], 2000, np.random.default_rng(3))

# Raster data
st, c = V['A2']['raster']
nC = st.shape[0]

cvA2 = np.std(V['A2']['switch_idx'][V['A2']['switch_idx'] >= 0] + 1) / np.mean(V['A2']['switch_idx'][V['A2']['switch_idx'] >= 0] + 1)
cvD = np.std(V['D']['switch_idx'] + 1) / np.mean(V['D']['switch_idx'] + 1)

lab_m = {'A': 'access, 1 gate', 'A2': 'access, 2-timescale gate', 'D': 'decaying memory'}
col_m = {'A': colA, 'A2': colA2, 'D': colD}

def dwell_hist(a, mm, col, sw, nmax=30):
    s = sw[sw >= 0] + 1; s = s[s <= nmax]; k = np.arange(1, nmax + 1)
    h = np.bincount(s, minlength=nmax + 1)[1:] / len(s)
    a.step(k, h, where='mid', color=col, lw=1.2)
    return s

from scipy.stats import erlang

plt.close('all')
fig = plt.figure(figsize=(7.2, 8.2))
gs = fig.add_gridspec(3, 3, wspace=0.5, hspace=0.75)
ax = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(8)]

# a raster
for i in range(nC):
    for k in range(c.shape[1]):
        ax[0].add_patch(plt.Rectangle((k, i), 0.9, 0.8, color=(colA2 if c[i, k] else '#e4e4e4'), lw=0))
    if (~st[i]).any():
        sw = np.argmax(~st[i]); ax[0].plot([sw - 0.05] * 2, [i - 0.05, i + 0.85], color='k', lw=1.0)
ax[0].set_xlim(0, 30); ax[0].set_ylim(nC, 0); ax[0].set_yticks([0.4, 9.4, 19.4]); ax[0].set_yticklabels(['1', '10', '20'])
ax[0].set_xlabel('Stimulus number (5.3 mm, 1/min)'); ax[0].set_ylabel('Simulated cell')
ax[0].set_title('One switch per cell (access fit)', loc='left')

# b
ax[1].plot(np.arange(60), cS.mean(0), 'o', ms=2, color=colA2, alpha=0.45, mec='none', label='2000 simulated cells')
for mm in ['A2', 'D']:
    ax[1].plot(np.arange(60), outs[mm]['hab_curve'], color=col_m[mm], lw=1.3, label=lab_m[mm])
ax[1].axhline(0.2051, color=grey, ls='--', lw=0.8); ax[1].axvline(6.047, color=grey, ls=':', lw=0.8)
ax[1].text(59, 0.23, 'reported plateau', ha='right', va='bottom', fontsize=6, color=grey)
ax[1].text(7.5, 0.97, 'reported t½', fontsize=6, color=grey, va='top')
ax[1].set_xlabel('Time (min), 1 stimulus/min'); ax[1].set_ylabel('Fraction contracting'); ax[1].set_ylim(0, 1.0)
ax[1].set_title('Graded population habituation', loc='left')
ax[1].legend(frameon=False, fontsize=6, loc='upper right', bbox_to_anchor=(1.0, 0.85))

# c
for mm in ['A2', 'D']:
    tt_, yy = outs[mm]['rec_curve']; ax[2].plot(tt_, yy, 'o-', color=col_m[mm], ms=3, lw=1.1)
ax[2].axhline(0.81, color=grey, ls='--', lw=0.8); ax[2].axvline(6.029, color=grey, ls=':', lw=0.8)
ax[2].text(40, 0.84, 'reported plateau', ha='right', fontsize=6, color=grey)
ax[2].text(7.5, 0.05, 'reported t½', fontsize=6, color=grey)
ax[2].set_xlabel('Time after 2 h training (min)'); ax[2].set_ylabel('Fraction contracting'); ax[2].set_ylim(0, 1.0)
ax[2].set_title('Recovery (probe taps)', loc='left')

# d
for mm in ['A2', 'D']:
    s = dwell_hist(ax[3], mm, col_m[mm], V[mm]['switch_idx'])
    pgeo = 1 / s.mean(); kk = np.arange(1, 31); g = pgeo * (1 - pgeo) ** (kk - 1); g /= g.sum()
    ax[3].plot(kk, g, ls=':', color=col_m[mm], lw=0.9)
ax[3].set_xlabel('Stimulus of switch (5.3 mm)'); ax[3].set_ylabel('Fraction of cells')
ax[3].set_title('Dwell vs geometric (dotted)', loc='left')
ax[3].text(29, ax[3].get_ylim()[1] * 0.9, f'CV access {cvA2:.2f}\nCV decaying {cvD:.2f}', ha='right', va='top', fontsize=6)

# e
cvv = {}
for mm in ['A2', 'D']:
    s = dwell_hist(ax[4], mm, col_m[mm], V[mm]['vh_switch'], nmax=80); cvv[mm] = s.std() / s.mean()
    kk = np.arange(1, 81); e = erlang.pdf(kk, 5, scale=s.mean() / 5); e /= e.sum()
    ax[4].plot(kk, e, ls=':', color=col_m[mm], lw=0.9)
ax[4].set_xlabel('Stimulus of switch (stepper force)'); ax[4].set_ylabel('Fraction of cells')
ax[4].set_title('Very high force vs Erlang-5', loc='left')
ax[4].text(79, ax[4].get_ylim()[1] * 0.9, f"CV access {cvv['A2']:.2f}\nCV decaying {cvv['D']:.2f}\nErlang-5 0.45",
           ha='right', va='top', fontsize=6)

# f residuals
for j, (mm, mk) in enumerate([('A', 's'), ('A2', 'o'), ('D', 'D')]):
    rr = fr[(fr.model == mm) & (fr.row_type == 'target')].standardized_residual.values
    ax[5].plot(np.clip(rr, -5, 5), y + (j - 1) * 0.25, mk, ms=3, color=col_m[mm], mec='none',
               label=f"{lab_m[mm]} (χ² {summ[mm]['chi2']:.1f})")
ax[5].axvline(0, color=grey, lw=0.6); ax[5].set_yticks(y); ax[5].set_yticklabels(labs); ax[5].invert_yaxis()
ax[5].set_xlabel('Standardized residual'); ax[5].set_xlim(-5.5, 5.5)
ax[5].set_title('Fit to text-reported targets', loc='left')

# g
for mm in ['A', 'A2', 'D']:
    ax[6].plot(delays_h, R[mm]['sav'], 'o-', ms=2.5, color=col_m[mm], lw=1.1)
ax[6].set_xscale('log'); ax[6].set_xticks([0.25, 1, 6, 24, 168]); ax[6].set_xticklabels(['0.25', '1', '6', '24', '168'])
ax[6].axvline(6, color=grey, ls=':', lw=0.8); ax[6].text(6.6, 0.95, 'fitted\n(6 h)', fontsize=6, color=grey, va='top')
ax[6].set_xlabel('Rest before retraining (h)'); ax[6].set_ylabel('Savings')
ax[6].set_title('Long-delay savings', loc='left')

# h
for mm in ['A', 'A2', 'D']:
    ax[7].plot(nd, R['key_div'][mm], 'o-', ms=2.5, color=col_m[mm], lw=1.1)
ax[7].axhline(R['D']['key_nv'][0], color=grey, ls=':', lw=0.7)
ax[7].text(6, 0.82, 'naive + key', ha='right', fontsize=6, color=grey)
ax[7].set_xlabel('Divisions during rest (1 per 24 h)')
ax[7].set_ylabel('Probe response after key')
ax[7].set_ylim(0, 1)
ax[7].set_title('Key reinstatement', loc='left')

# legend panel
axl = fig.add_subplot(gs[2, 2]); axl.axis('off')
hs = [mpl.lines.Line2D([], [], color=col_m[mm], marker=mk, ms=4, lw=1.2,
                        label=f"{lab_m[mm]}  (χ² {summ[mm]['chi2']:.1f}, k={summ[mm]['k']})")
      for mm, mk in [('A', 's'), ('A2', 'o'), ('D', 'D')]]
hs.append(mpl.lines.Line2D([], [], color=grey, ls='--', lw=0.8, label='Rajan et al. text value'))
axl.legend(handles=hs, frameon=False, fontsize=6, loc='center left')

for i, a in enumerate(ax):
    panel_letter(a, 'abcdefgh'[i]); a.margins(0.04)

fig.savefig('../results/fig_switching_fit.png', dpi=300, bbox_inches='tight')