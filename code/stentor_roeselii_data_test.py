"""
Test of the store-and-gate hierarchy model against recorded Stentor roeselii behaviour
(Figure 7 and the "Testing the hierarchy model against recorded S. roeselii behaviour" section).

Inputs (place in data/raw/):
  Dexter_2019_DataS1.xlsx  - supplemental spreadsheet (Data S1, mmc2.xlsx) of
                             Dexter, Prabakaran & Gunawardena (2019) Curr Biol 29:4323
  Trinh_2019_Table1.xlsx   - Table 1 (catalogued behavioural responses of all organisms) of
                             Trinh, Wayland & Prabakaran (2019) J R Soc Interface 16:20190410

Outputs: results/*.csv, results/data_test_summary.txt, results/fig7_data_test_regenerated.png
Run:  python code/stentor_roeselii_data_test.py   (paths resolve relative to the repository)   (about 3 min)
"""
import itertools, os
import numpy as np, pandas as pd, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import fisher_exact, binomtest
from statsmodels.stats.proportion import proportion_confint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
RAW = "data/raw"
FILE_A = os.path.join(RAW, "Dexter_2019_DataS1.xlsx")
FILE_B = os.path.join(RAW, "Trinh_2019_Table1.xlsx")
os.makedirs("results", exist_ok=True)
LOG = []
def report(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)

# ---------- figure style helpers ----------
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




# ---------- Dataset A: Dexter 2019, pulsed beads, time-stamped rows ----------
# Each video row is followed by a time-stamped row; each spreadsheet cell in columns D..M
# records one organism (R initial rest, P pulse, A ciliary alteration, B bending,
# C contraction, D detachment). Four long sequences ("see below": 9A, 12B, 14E, 18B) are
# stored at the bottom of the sheet; three cells (12B, 14C, 14E) reanchor (R) after
# detaching (D) and are followed up to their first detachment.
dfA = pd.ExcelFile(FILE_A).parse("Sheet1", header=None)
def tsec(s):
    m, sx = s.split(":"); return int(m) * 60 + int(sx)
see_below = {}
for i in range(len(dfA)):
    c0 = str(dfA.iloc[i, 0]) if pd.notna(dfA.iloc[i, 0]) else ""
    if c0.startswith("Sequence with times for "):
        vid_k = c0.replace("Sequence with times for ", "").strip()
        see_below[vid_k] = [str(v).strip() for v in dfA.iloc[i, 1:13].tolist() if pd.notna(v) and str(v).strip()]
A = []; video = None; day = None
for i in range(6, len(dfA)):
    r = dfA.iloc[i].tolist()
    if pd.notna(r[2]):
        video = str(r[2]).strip(); day = r[1]; continue
    cells = [str(v).strip() for v in r[3:13] if pd.notna(v) and str(v).strip()]
    if not cells or video is None:
        continue
    if cells[0].lower() == "see below":
        cells = see_below.get(video, [])
    for org, cell_str in enumerate(cells):
        toks = re.findall(r"(R|P|A|B|C|D)(?:\((\d+:\d+)\))?", cell_str)
        pulse = 0; started = False
        for sym, t in toks:
            if sym == "R":
                if not started:
                    started = True; continue
                else:
                    break
            if sym == "P": pulse += 1
            A.append(dict(video=video, day=day, org=f"{video}_{org}", sym=sym,
                          t=tsec(t) if t else np.nan, pulse=pulse))
            if sym == "D":
                break
    video = None
A = pd.DataFrame(A)

# ---------- Dataset B: Trinh 2019, continuous carmine beads ----------
dfB = pd.ExcelFile(FILE_B).parse("Sheet1", header=None)
hdr = dfB.iloc[1].tolist()
Bd = dfB.iloc[2:, :14].copy(); Bd.columns = hdr[:14]
Bd["Exp #"] = Bd["Exp #"].ffill(); Bd["Day #"] = Bd["Day #"].ffill()
Bd = Bd[Bd["Behavioural sequence"].notna()].copy()
for c in ["Rest(s)", "Bending(s)", "Cilia(s)", "Contraction_time(s)", "Contraction_number", "Leave"]:
    Bd[c] = pd.to_numeric(Bd[c], errors="coerce")
Bd["seq"] = Bd["Behavioural sequence"].astype(str).str.strip()

# ---------- 1. Leave hazard per contraction ----------
def hazard(n, left, kmax=6):
    rows = []
    for k in range(0, kmax + 1):
        risk = (n >= k).sum(); ev = ((n == k) & left).sum()
        lo, hi = proportion_confint(ev, risk, method="wilson") if risk else (np.nan, np.nan)
        rows.append(dict(k=k, at_risk=int(risk), left=int(ev), hazard=ev / risk if risk else np.nan, lo=lo, hi=hi))
    return pd.DataFrame(rows)

def trend(n, left, kmin=1):
    """Logistic regression of leaving on contraction number, person-period data."""
    X = []; y = []
    for ni, li in zip(n, left):
        for k in range(kmin, int(ni) + 1):
            X.append(k); y.append(int(li and k == ni))
    m = sm.Logit(np.array(y), sm.add_constant(np.array(X, float))).fit(disp=0)
    return m.params[1], m.bse[1], m.pvalues[1], len(y)

orgA = A.groupby("org").agg(n=("sym", lambda s: (s == "C").sum()),
                            left=("sym", lambda s: (s == "D").any()),
                            npulse=("pulse", "max")).reset_index()
orgA_ex = orgA[orgA.n < 20]          # one organism with 20 contractions excluded, as in the original report
orgA.to_csv("results/dexter2019_organisms.csv", index=False)
hA = hazard(orgA_ex.n.values, orgA_ex.left.values).assign(dataset="Dexter2019_pulsed")
hB = hazard(Bd.Contraction_number.values.astype(int), Bd.Leave.values.astype(bool), kmax=10).assign(dataset="Trinh2019_continuous")
hA.to_csv("results/hazard_pulsed.csv", index=False); hB.to_csv("results/hazard_continuous.csv", index=False)
report("Pulsed: organisms %d, detached %d, detached without contraction %d" %
       (len(orgA_ex), orgA_ex.left.sum(), ((orgA_ex.n == 0) & orgA_ex.left).sum()))
report("Continuous: organisms %d, left %d, left without contraction %d" %
       (len(Bd), Bd.Leave.sum(), ((Bd.Contraction_number == 0) & (Bd.Leave == 1)).sum()))
tA = trend(orgA_ex.n.values, orgA_ex.left.values); tB = trend(Bd.Contraction_number.values, Bd.Leave.values.astype(bool))
report("Hazard trend pulsed: slope %.3f (SE %.3f), p = %.3f, %d person-periods" % tA)
report("Hazard trend continuous: slope %.3f (SE %.3f), p = %.3f, %d person-periods" % tB)

# ---------- 2. Pulse-by-pulse responses and the history effect (pulsed data) ----------
segA = []
for (o, p), g in A[(A.pulse > 0) & (A.org.isin(orgA_ex.org))].groupby(["org", "pulse"]):
    beh = "".join(g.sym[g.sym != "P"].tolist())
    segA.append(dict(org=o, pulse=p, beh=beh,
                     lat=(g.t[g.sym != "P"].min() - g.t[g.sym == "P"].min()) if (g.sym != "P").any() else np.nan))
SA = pd.DataFrame(segA)
SA["resp"] = SA.beh.str.len() > 0
SA["C_first"] = SA.beh.str.startswith("C")
SA["rev"] = SA.beh.str.contains(r"C[^D]*[AB]")
SA.to_csv("results/dexter2019_pulse_responses.csv", index=False)
R_ = SA[SA.resp]
f1 = R_[R_.pulse == 1]; fl = R_[R_.pulse > 1]
n1, k1, nl, kl = len(f1), int(f1.C_first.sum()), len(fl), int(fl.C_first.sum())
OR, p_fisher = fisher_exact([[k1, n1 - k1], [kl, nl - kl]])
report("Responding pulses %d. Contraction first: first pulse %d/%d, later pulses %d/%d; Fisher p = %.3f" % (len(R_), k1, n1, kl, nl, p_fisher))
pairs = []
for o, g in R_.groupby("org"):
    if (g.pulse == 1).any() and (g.pulse > 1).any():
        pairs.append((bool(g[g.pulse == 1].C_first.iloc[0]), g[g.pulse > 1].C_first.mean() > 0.5))
P = pd.DataFrame(pairs, columns=["first", "later_major"])
b = int(((~P["first"]) & P.later_major).sum()); c_ = int((P["first"] & ~P.later_major).sum())
report("Within cells (%d with first and later responses): %d switched to contraction first, %d away; sign test p = %.3f"
       % (len(P), b, c_, binomtest(b, b + c_, 0.5).pvalue))
report("Median latency of first response: first pulse %g s, later pulses %g s" % (f1.lat.median(), fl.lat.median()))

# ---------- 3. Fit of the store-sets-kinase-rate gate to the continuous data ----------
B = Bd.copy()
B["first"] = B.seq.str.replace("r", "", regex=False).str[0]
B["reversal"] = B.seq.str.contains(r"C[^L]*[BR]")
B["T"] = B[["Rest(s)", "Bending(s)", "Cilia(s)", "Contraction_time(s)"]].sum(axis=1)
d = dict(p_leave=B.Leave.mean(),
         p_leave_noC=((B.Contraction_number == 0) & (B.Leave == 1)).mean(),
         first_B=(B["first"] == "B").mean(), first_R=(B["first"] == "R").mean(),
         first_C=(B["first"] == "C").mean(), p_reversal=B.reversal.mean(),
         median_nC=B.Contraction_number.median(),
         median_T_leavers=B.loc[B.Leave == 1, "T"].median())
dur = dfB.iloc[2:, [3, 4]].copy(); dur.columns = ["exp", "dur"]; dur["exp"] = dur["exp"].ffill()
def dsec(v):
    if pd.isna(v): return np.nan
    p = str(v).split(":"); return int(p[0]) * 60 + int(p[1]) if len(p) >= 2 else np.nan
dur["s"] = dur.dur.map(dsec)
expdur = dur.dropna(subset=["s"]).groupby("exp").s.first()
B["tobs"] = B["Exp #"].map(expdur)
TOBS = B.tobs.fillna(B.tobs.median()).values      # each organism observed for its experiment's duration
TARG = np.array(list(d.values()))
NAMES = ["P(leave)", "P(leave, no contraction)", "first = bend", "first = cilia", "first = contraction",
         "P(reversal)", "median contractions", "median time to leave (s)"]
SE = np.array([np.sqrt(p * (1 - p) / len(B)) for p in TARG[:6]] + [0.5, 25.0])

def gate_trial2(rng, kp, kd, q, thD, t_max, n_sites):
    """Gillespie simulation of the multisite gate A (0..n_sites). Phosphorylation adds one site,
    or with probability q a processive run of 1+Geom(0.5) sites; dephosphorylation removes one.
    Behaviour = deepest layer with A >= threshold (bend 2, cilia 5, contraction 8, detach thD)."""
    th = np.array([2, 5, 8, thD]); Aa = 0; t = 0.0
    beh = lambda a: int(np.searchsorted(th, a, side="right"))
    segs = []; cur = 0; start = 0.0
    while t < t_max:
        ru, rd = kp * (n_sites - Aa), kd * Aa; R = ru + rd
        dt = rng.exponential(1 / R)
        if t + dt > t_max: break
        t += dt
        if rng.random() < ru / R:
            Aa = min(n_sites, Aa + 1 + (rng.geometric(0.5) if (q > 0 and rng.random() < q) else 0))
        else:
            Aa -= 1
        nb = beh(Aa)
        if nb != cur:
            segs.append((cur, start, t)); cur, start = nb, t
        if cur == 4:
            segs.append((4, t, t)); return segs, t
    segs.append((cur, start, t_max)); return segs, np.nan

def score(segs, md=2.0):
    vis = [s[0] for s in segs if (s[2] - s[1]) >= md or s[0] == 4]   # 2-s minimum dwell, as scored by eye
    seq = []
    for b_ in vis:
        if b_ != 0 and (not seq or seq[-1] != b_): seq.append(b_)
    return seq

def stats(par, reps=8, seed=7, sig=0.0, return_all=False):
    kp, kd, q, thD = par; thD = int(round(thD)); n_sites = max(12, thD + 1)
    rng = np.random.default_rng(seed); zz = np.random.default_rng(seed + 1).standard_normal(len(TOBS) * reps)
    out = []
    for tm, zi in zip(np.tile(TOBS, reps), zz):
        segs, td = gate_trial2(rng, kp * np.exp(sig * zi), kd, q, thD, tm, n_sites)
        seq = score(segs); nC = seq.count(3); left = not np.isnan(td); first = seq[0] if seq else 0
        rev = any(0 < b_ < 3 and 3 in seq[:i] for i, b_ in enumerate(seq))
        out.append((left, left and nC == 0, first == 1, first == 2, first == 3, rev, nC, td))
    o = np.array(out, dtype=float); lt = o[o[:, 0] == 1, 7]
    s = np.array([o[:, 0].mean(), o[:, 1].mean(), o[:, 2].mean(), o[:, 3].mean(), o[:, 4].mean(),
                  o[:, 5].mean(), np.median(o[:, 6]), np.median(lt) if len(lt) else 1e4])
    return (s, o) if return_all else s

def obj(x):
    kp, kd, q, thD = np.exp(x[0]), np.exp(x[1]), 1 / (1 + np.exp(-x[2])), x[3]
    if not (9 <= thD <= 16): return 1e6
    return float(np.sum(((stats((kp, kd, q, thD), reps=4) - TARG) / SE) ** 2))

best = None
for kp, kd, q, thD in itertools.product([0.01, 0.03, 0.08], [0.005, 0.02, 0.06], [0.0, 0.3, 0.6], [11, 13, 15]):
    x = [np.log(kp), np.log(kd), np.log((q + 1e-3) / (1 - q + 1e-3)), thD]
    f = obj(x)
    if best is None or f < best[0]: best = (f, x)
fits = []
for thD in [10, 11, 12, 13]:
    r = minimize(lambda x: obj(list(x) + [thD]), np.array(best[1][:3]), method="Nelder-Mead",
                 options=dict(maxiter=120, xatol=1e-2, fatol=0.1))
    fits.append((r.fun, thD, r.x))
fbest = min(fits, key=lambda z_: z_[0]); thD = fbest[1]; xb = fbest[2]
par = (np.exp(xb[0]), np.exp(xb[1]), 1 / (1 + np.exp(-xb[2])), thD)
s, o = stats(par, reps=20, seed=11, return_all=True)
chi2 = float(np.sum(((s - TARG) / SE) ** 2))
fitt = pd.DataFrame(dict(target=NAMES, data=TARG, model_fit=s, se_used=SE, z=(s - TARG) / SE))
fitt["params"] = "kp=%.4f kd=%.4f q=%.3f thD=%d" % par
fitt.to_csv("results/rsif_gate_fit.csv", index=False)
report("Gate fit: kp=%.4f kd=%.4f q=%.3f detachment threshold=%d; chi2 = %.2f (4 parameters)" % (par + (chi2,)))
report(fitt[["target", "data", "model_fit", "z"]].round(3).to_string(index=False))

# 3b. Same model with log-normal cell-to-cell variation in the phosphorylation rate
def obj_h(x, thD):
    kp, kd, q, sg = np.exp(x[0]), np.exp(x[1]), 1 / (1 + np.exp(-x[2])), np.exp(x[3])
    return float(np.sum(((stats((kp, kd, q, thD), reps=4, sig=sg) - TARG) / SE) ** 2))
fh = []
for thDh in [11, 12]:
    for sig0 in [0.5, 1.0, 1.5]:
        r = minimize(lambda x: obj_h(x, thDh), np.array([xb[0], xb[1], xb[2], np.log(sig0)]), method="Nelder-Mead",
                     options=dict(maxiter=150, xatol=1e-2, fatol=0.1))
        fh.append((r.fun, thDh, r.x))
fb = min(fh, key=lambda z_: z_[0]); xh = fb[2]
parh = (np.exp(xh[0]), np.exp(xh[1]), 1 / (1 + np.exp(-xh[2])), fb[1]); sgh = np.exp(xh[3])
sh = stats(parh, reps=20, seed=11, sig=sgh)
chi2h = float(np.sum(((sh - TARG) / SE) ** 2))
report("Heterogeneous gate fit: kp=%.4f kd=%.4f q=%.3f thD=%d sigma=%.3f; chi2 = %.2f (5 parameters)" % (parh + (sgh, chi2h)))

# 3c. Predicted history effect: store raises the kinase rate (x1.87) in experienced cells
def first_C_frac(rate_mult, n=3000, seed=3, tmax=60.0):
    rng = np.random.default_rng(seed); k = 0; m = 0
    for _ in range(n):
        segs, td = gate_trial2(rng, par[0] * rate_mult, par[1], par[2], int(par[3]), tmax, 12)
        seq = [b_ for b_ in [x[0] for x in segs if (x[2] - x[1]) >= 2.0 or x[0] == 4] if b_ != 0]
        if seq: m += 1; k += (seq[0] >= 3)
    return k / m
report("Model contraction-first fraction, naive vs experienced (kinase x1.87): %.3f vs %.3f" % (first_C_frac(1.0), first_C_frac(1.87)))

# ---------- 4. Figure 7 ----------
hmf = hazard(o[:, 6].astype(int), o[:, 0].astype(bool), kmax=8)
hmf = hmf[(hmf.k >= 1) & (hmf.at_risk >= 30)]
apply_figure_style()
CA, CB_, GM = "#1f5fa8", "#d08c2a", "#555555"
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1.25, 0.8]))
a = ax[0]
for h, lab, col, dx in [(hA, "pulsed (2019 Curr Biol, n=%d)" % len(orgA_ex), CB_, -0.12),
                        (hB, "continuous (2019 J R Soc Interface, n=%d)" % len(Bd), CA, 0.12)]:
    hh = h[(h.k >= 1) & (h.k <= 8) & (h.at_risk >= 4)]
    a.errorbar(hh.k + dx, hh.hazard, yerr=[hh.hazard - hh.lo, hh.hi - hh.hazard], fmt="o", ms=3.5,
               color=col, lw=0.8, capsize=1.5, label=lab)
a.plot(hmf.k, hmf.hazard, "-", color=GM, lw=1.2, label="gate model fitted to continuous data")
a.set_xlabel("Contraction number"); a.set_ylabel("P(leave before next contraction)")
a.set_ylim(0, 1.05); a.set_xticks(range(1, 9))
a.set_title("Leaving does not become more likely", loc="left", fontsize=7)
a.legend(frameon=False, fontsize=5.5, loc="upper left")
b_ = ax[1]; idx = np.arange(6)
b_.scatter(TARG[:6], idx, marker="o", s=22, color=CA, label="data (continuous)", zorder=3)
b_.scatter(s[:6], idx, marker="D", s=16, facecolors="none", edgecolors=GM, lw=1, label="fitted gate model", zorder=3)
for i in idx: b_.plot([TARG[i], s[i]], [i, i], color="0.8", lw=0.8, zorder=1)
b_.set_yticks(idx)
b_.set_yticklabels(["leave", "leave with no\ncontraction", "first: bend", "first: cilia",
                    "first: contraction", "reversal after\ncontraction"], fontsize=6)
b_.invert_yaxis(); b_.set_xlabel("Fraction of cells"); b_.set_xlim(-0.03, 0.95)
b_.set_title("Fit misses direct contraction, reversals", loc="left", fontsize=7)
b_.legend(frameon=False, fontsize=5.5, loc="center right", bbox_to_anchor=(1.0, 0.5))
c = ax[2]; fr = [k1 / n1, kl / nl]
ci = [proportion_confint(k1, n1, method="wilson"), proportion_confint(kl, nl, method="wilson")]
c.bar([0, 1], fr, color=CB_, alpha=0.85, width=0.6)
c.errorbar([0, 1], fr, yerr=[[fr[i] - ci[i][0] for i in range(2)], [ci[i][1] - fr[i] for i in range(2)]],
           fmt="none", color="k", lw=0.8, capsize=2)
c.set_xticks([0, 1]); c.set_xticklabels(["first\npulse", "later\npulses"])
c.set_ylabel("Response starts with contraction"); c.set_ylim(0, 1)
c.text(0.5, 0.92, "p = %.3f" % p_fisher, ha="center", fontsize=6)
c.set_title("Later pulses skip early steps", loc="left", fontsize=7)
c.text(0, 0.03, "n=%d" % n1, ha="center", fontsize=5.5, color="white")
c.text(1, 0.03, "n=%d" % nl, ha="center", fontsize=5.5, color="white")
for a_, l in zip(ax, "ABC"): panel_letter(a_, l)
fig.tight_layout(w_pad=1.0)
fig.savefig("results/fig7_data_test_regenerated.png", dpi=300)
open("results/data_test_summary.txt", "w").write("\n".join(LOG) + "\n")
