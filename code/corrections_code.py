"""corrections_code.py -- analyses for the referee-response 'Corrections' track.
Parts: A Theorem 2 degenerate case (DecayModel, Hill read-out); B Eckert sweep at all
four delays + Figure 2 v2; C S. roeselii hierarchy v2 (store/gate); D division share curve.
Run from code/: reads ../data/eckert_sweep_mu1.csv and ../data/decay_rate_check.csv; writes ../results and ../figures.
Run:  python corrections_code.py   (writes CSVs + PNGs into the working directory)
"""
import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import sys, numpy as np, pandas as pd
from collections import Counter
from scipy import stats
sys.path.insert(0, '.')
import models as M
from models import DecayModel, AccessModel, PooledAccessModel, train, pulses_to_criterion, snapshot, restore

# =====================================================================================
# C. Hierarchy v2 model (store/gate)
# =====================================================================================
"""Hierarchy v2: S. roeselii avoidance hierarchy with an explicit store/gate split.

GATE  = reversible multisite counter A (0..n sites). Opened (phosphorylated) only while
        the irritant is present; a phosphatase removes sites (rate kd per site), so the
        gate closes at rest. Behaviour = deepest layer opened (A >= theta_i).
STORE = permanent scalar S in [0,1], never decays. Written only by suprathreshold access
        (time spent with A >= theta_write during an exposure episode):
            S <- 1 - (1-S) * exp(-ws * T_supra)      (applied at the end of the episode)
        The store is silent at rest; it acts only through the gate:
          'rate'   variant: kinase rate kp_eff = kp * (1 + beta*S)   (store x gate, cf. E = alpha*G*S)
          'offset' variant: gate rests at A_rest = round(a_max*S) sites, with a_max = theta_1 - 1
                            so that the resting offset is behaviourally silent.
OLD model (manuscript v1): experienced cells start at A0 = 4 (entered by hand).
Time in seconds.
"""

THETA = (2, 5, 8, 11)
PAR = dict(n_sites=12, theta=THETA, kp=0.03, kd=0.005, t_max=600.0)

def gate_trial(rng, n_sites=12, theta=THETA, kp=0.03, kd=0.005, q=0.0, A0=0,
               t_max=600.0, rate_mult=1.0, theta_write=8):
    """Gillespie trial. Returns (segments, t_detach, T_supra).
    segments: list of (behaviour, start, end) for every behaviour visit (no filtering)."""
    A, t = A0, 0.0
    th = np.asarray(theta)
    beh = lambda a: int(np.searchsorted(th, a, side="right"))
    segs = []; cur, start = beh(A), 0.0; T_supra = 0.0
    kpe = kp * rate_mult
    while t < t_max:
        r_up, r_dn = kpe * (n_sites - A), kd * A
        R = r_up + r_dn
        if R == 0: break
        dt = rng.exponential(1.0 / R)
        if t + dt > t_max:
            if A >= theta_write: T_supra += t_max - t
            t = t_max; break
        if A >= theta_write: T_supra += dt
        t += dt
        if rng.random() < r_up / R:
            step = 1 + (rng.geometric(0.5) if (q > 0 and rng.random() < q) else 0)
            A = min(n_sites, A + step)
        else:
            A -= 1
        nb = beh(A)
        if nb != cur:
            segs.append((cur, start, t)); cur, start = nb, t
        if cur == 4:
            segs.append((4, t, t)); break
    return segs, (t if cur == 4 else np.nan), T_supra

def sequence(segs, min_dwell):
    obs = [s[0] for s in segs if (s[2] - s[1]) >= min_dwell or s[0] == 4]
    seq = []
    for x in obs:
        if x != 0 and (not seq or seq[-1] != x): seq.append(x)
    return seq

def classify(seq):
    if not seq or seq[-1] != 4: return "no detachment"
    if seq == [1, 2, 3, 4]: return "full ordered"
    if any(b < a for a, b in zip(seq, seq[1:])): return "order reversal"
    return "skipped step(s)"

CLASSES = ["full ordered", "skipped step(s)", "order reversal", "no detachment"]

def experience(rng, n_prior, q, variant, ws=0.05, beta=1.0, rest=3600.0, kd=0.005):
    """Run n_prior irritant episodes from a naive cell, write the store after each, rest.
    Returns (S, rate_mult, A_start) for the test trial."""
    S = 0.0
    a_max = THETA[0] - 1
    for _ in range(n_prior):
        mult = 1 + beta * S if variant == "rate" else 1.0
        A0 = int(round(a_max * S)) if variant == "offset" else 0
        _, _, Ts = gate_trial(rng, q=q, A0=A0, rate_mult=mult)
        S = 1 - (1 - S) * np.exp(-ws * Ts)
    # rest: gate closes (phosphatase); each site survives with prob exp(-kd*rest) -> ~0
    mult = 1 + beta * S if variant == "rate" else 1.0
    A_rest = int(round(a_max * S)) if variant == "offset" else 0
    return S, mult, A_rest

def run_condition(seed, n, q, model, n_prior=1, ws=0.05, beta=1.0):
    """model: 'naive', 'old_A0', 'rate', 'offset'. Returns DataFrame-like dict list."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        S, mult, A0 = 0.0, 1.0, 0
        if model == "old_A0": A0 = 4
        elif model in ("rate", "offset"):
            S, mult, A0 = experience(rng, n_prior, q, model, ws=ws, beta=beta)
        segs, td, _ = gate_trial(rng, q=q, A0=A0, rate_mult=mult)
        out.append(dict(S=S, t_detach=td,
                        cls_filter=classify(sequence(segs, 2.0)),
                        cls_nofilter=classify(sequence(segs, 0.0))))
    return out

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h

# ---------- deterministic threshold ladder (Staddon-type) ----------
def ladder_trial(kp, kd, A0=0.0, n_sites=12, theta=THETA, t_max=600.0, rate_mult=1.0):
    """Deterministic mean-field integrator dA/dt = kp_eff (n-A) - kd A. Returns segments."""
    k = kp * rate_mult; lam = k + kd; Astar = k * n_sites / lam
    th = np.asarray(theta, float)
    beh = lambda a: int(np.searchsorted(th, a + 1e-12, side="right"))
    # crossing times of each threshold above A0 (A(t) monotone toward Astar)
    times = []
    for thr in th:
        if A0 >= thr: times.append(0.0)
        elif Astar > thr: times.append(-np.log((Astar - thr) / (Astar - A0)) / lam)
        else: times.append(np.inf)
    segs = []; cur = beh(A0); start = 0.0
    for i, tc in enumerate(times):
        if tc == 0.0 or tc > t_max: continue
        segs.append((cur, start, tc)); cur, start = i + 1, tc
    if cur == 4: segs.append((4, start, start)); td = start
    else: segs.append((cur, start, t_max)); td = np.nan
    return segs, td

# ---------- first-passage times for the gamma-shape sweep ----------
def fpt(rng, n_sites, thr, kp, kd, q, t_max=2e4):
    A, t = 0, 0.0
    while t < t_max:
        r_up, r_dn = kp * (n_sites - A), kd * A; R = r_up + r_dn
        t += rng.exponential(1.0 / R)
        if rng.random() < r_up / R:
            A = min(n_sites, A + 1 + (rng.geometric(0.5) if (q > 0 and rng.random() < q) else 0))
        else:
            A -= 1
        if A >= thr: return t
    return np.nan

# =====================================================================================
# A. Theorem 2, degenerate read-out: deficit vs savings decay rates in DecayModel
# =====================================================================================
TAU2 = 24 * 60.0; MU1 = 1 / TAU2          # DecayModel slowest rest rate (per minute)

def hill_deficit(E, K=0.35, h=4.0):
    x = (max(E, 0.0) / K) ** h; return x / (1 + x)      # 1 - P without cancellation

def decay_curves(h, taus, N=10):
    """Train 60 pulses (ISI 1 min), rest tau, then probe deficit D and savings
    S = mean_j [P_naive,j - P_retrain,j] over the first N retraining pulses."""
    orig = M.p_contract
    M.p_contract = lambda E, K=0.35, hh=h: 1.0 / (1.0 + (max(E, 0.0) / K) ** hh)
    try:
        naive = train(DecayModel(), n=N)
        m = DecayModel(); train(m, n=60); s = snapshot(m)
        D, S = [], []
        for tau in taus:
            restore(m, s); m.relax(tau)
            D.append(hill_deficit(m.expressed(0), h=h))
            S.append(np.mean(naive - train(m, n=N)))
        return np.array(D), np.array(S)
    finally:
        M.p_contract = orig

def part_A():
    taus = TAU2 * np.linspace(0.25, 12, 48)
    rows, curves = [], {}
    for h in [1.0, 2.0, 4.0]:
        D, S = decay_curves(h, taus); curves[h] = (taus / TAU2, D, S)
        for lo, hi in [(2, 8), (4, 12), (8, 12)]:
            sel = (taus >= lo * TAU2) & (taus <= hi * TAU2)
            rD = -np.polyfit(taus[sel], np.log(D[sel]), 1)[0] / MU1
            rS = -np.polyfit(taus[sel], np.log(S[sel]), 1)[0] / MU1
            rows.append(dict(hill_h=h, window_tau2=f"{lo}-{hi}", deficit_rate_over_mu1=rD,
                             savings_rate_over_mu1=rS, ratio=rD / rS))
    # criterion savings vs probe deviation at intermediate delays (default h=4)
    inter = []
    for d in [0.5, 1, 2, 3, 5]:
        m = DecayModel(); c0 = train(m); m.relax(d * 1440); c1 = train(m)
        inter.append(dict(rest_days=d, probe_deviation=1 - c1[0],
                          savings_criterion=1 - pulses_to_criterion(c1) / pulses_to_criterion(c0)))
    return pd.DataFrame(rows), curves, pd.DataFrame(inter)

# =====================================================================================
# B. Eckert et al. sweep at all four delays
# =====================================================================================
def part_B(sw):
    rows = []
    for k in [1, 3, 10, 30]:
        for thr in [0.05, 0.02]:
            near = sw[f'dev_rec_{k}'] < thr
            for eff, col in [('savings > 0.05', f'sav_{k}'), ('|savings| > 0.05', f'abs_sav_{k}'),
                             ('key effect > 0.05', f'key_{k}'), ('|key effect| > 0.05', f'abs_key_{k}')]:
                msk = near & (sw[col] > 0.05); sub = sw[msk]
                rows.append(dict(rest_over_mu1=k, probe_within=thr, effect=eff, n_sets=int(msk.sum()),
                                 n_total=len(sw), n_feedforward=int((sub.model == 'CIFF').sum()),
                                 n_feedback=int((sub.model == 'CNF').sum()),
                                 kinds=dict(sub.kind.value_counts()), max_effect=sub[col].max() if len(sub) else np.nan,
                                 n_probe_within=int(near.sum())))
    B = pd.DataFrame(rows)
    sel = (sw.dev_rec_1 < 0.05) & (sw.sav_1 > 0.05)
    sub = sw[sel]
    tc = dict(n=int(sel.sum()), sav3_over_sav1_median=(sub.sav_3 / sub.sav_1).median(),
              sav3_over_sav1_min=(sub.sav_3 / sub.sav_1).min(), sav3_over_sav1_max=(sub.sav_3 / sub.sav_1).max(),
              expected_exp_minus2=np.exp(-2))
    sel3 = (sw.dev_rec_3 < 0.05) & (sw.sav_3 > 0.05); s3 = sw[sel3]
    tc.update(n3=int(sel3.sum()), sav10_over_sav3_median=(s3.sav_10 / s3.sav_3).median(),
              sav10_over_sav3_min=(s3.sav_10 / s3.sav_3).min(), sav10_over_sav3_max=(s3.sav_10 / s3.sav_3).max(),
              expected_exp_minus7=np.exp(-7))
    return B, tc, sel

def excess_savings(cls, rest_min, N=10):
    m = cls(); c0 = train(m, n=60); hab = c0[-1]; m.relax(rest_min); c1 = train(m, n=N)
    return 1 - np.sum(c1 - hab) / np.sum(c0[:N] - hab), abs(c1[0] - c0[0]) / c0[0]

# =====================================================================================
# C. Hierarchy runs
# =====================================================================================
def run_cond(seed, n, q, model, n_prior=1):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        S, mult, A0 = 0.0, 1.0, 0
        if model == 'old_A0': A0 = 4
        elif model in ('rate', 'offset'): S, mult, A0 = experience(rng, n_prior, q, model)
        segs, td, _ = gate_trial(rng, q=q, A0=A0, rate_mult=mult)
        out.append(dict(S=S, t_detach=td, seq_f=sequence(segs, 2.0), seq_n=sequence(segs, 0.0), segs=segs))
    return out

def summarise(o, label, **meta):
    n = len(o); rows = []
    td = np.array([r['t_detach'] for r in o]); tdd = td[~np.isnan(td)]
    a_ml = stats.gamma.fit(tdd, floc=0)[0]; a_mom = tdd.mean() ** 2 / tdd.var()
    for filt, key in [('2 s filter', 'seq_f'), ('no filter', 'seq_n')]:
        cl = Counter(classify(r[key]) for r in o)
        early = sum(1 for r in o if classify(r[key]) != 'no detachment' and r[key][0] != 1)
        d = dict(condition=label, scoring=filt, n=n, **meta)
        for c in CLASSES + ['early skip (first behaviour not bend)']:
            k = early if c.startswith('early') else cl[c]
            lo, hi = wilson(k, n); d[c] = k / n; d[c + ' CI95'] = f"[{lo:.3f}, {hi:.3f}]"
        d.update(median_t_detach_s=np.median(tdd), gamma_shape_ML=a_ml, gamma_shape_moment=a_mom,
                 median_S=float(np.median([r['S'] for r in o])))
        rows.append(d)
    return rows

CONDS = [('Distributive, naive', 0.0, 'naive', 1), ('Semi-processive, naive', 0.3, 'naive', 1),
         ('Distributive, experienced (v1: A0=4 by hand)', 0.0, 'old_A0', 1),
         ('Semi-processive, experienced (v1: A0=4 by hand)', 0.3, 'old_A0', 1),
         ('Distributive, experienced (v2: store sets kinase rate, 1 prior episode)', 0.0, 'rate', 1),
         ('Semi-processive, experienced (v2: store sets kinase rate, 1 prior episode)', 0.3, 'rate', 1),
         ('Distributive, experienced (v2: store sets kinase rate, 3 prior episodes)', 0.0, 'rate', 3),
         ('Semi-processive, experienced (v2: store sets kinase rate, 3 prior episodes)', 0.3, 'rate', 3),
         ('Distributive, experienced (v2: store sets silent resting offset, 1 prior)', 0.0, 'offset', 1),
         ('Semi-processive, experienced (v2: store sets silent resting offset, 1 prior)', 0.3, 'offset', 1)]

def ladder_cond(label, kd, q, experienced, sigma, seed=7, n=3000, ws=0.05, beta=1.0):
    """Deterministic threshold ladder; optional lognormal cell-to-cell variability in kp.
    Semi-processive = mean-field rate kp*(1 + q*E[geom(0.5)]) = 1.6 kp."""
    rng = np.random.default_rng(seed)
    base = 0.03 * (1 + q * 2.0)
    kps = base * np.exp(sigma * rng.standard_normal(n) - sigma ** 2 / 2) if sigma > 0 else np.full(n, base)
    res = {'f': Counter(), 'n': Counter()}; early = {'f': 0, 'n': 0}; tds = []
    for kp in kps:
        mult = 1.0
        if experienced:                                   # deterministic prior episode writes the store
            segs, td = ladder_trial(kp, kd)
            t8 = [s[1] for s in segs if s[0] == 3]
            Ts = ((td if not np.isnan(td) else 600.0) - t8[0]) if t8 else 0.0
            mult = 1 + beta * (1 - np.exp(-ws * Ts))
        segs, td = ladder_trial(kp, kd, rate_mult=mult); tds.append(td)
        for key, md in [('f', 2.0), ('n', 0.0)]:
            sq = sequence(segs, md); c = classify(sq); res[key][c] += 1
            if c != 'no detachment' and sq[0] != 1: early[key] += 1
    tds = np.array(tds); rows = []
    for key, lab in [('f', '2 s filter'), ('n', 'no filter')]:
        d = dict(condition=label, scoring=lab, n=n, model_type='deterministic ladder', seed=seed)
        for c in CLASSES:
            k = res[key][c]; lo, hi = wilson(k, n); d[c] = k / n; d[c + ' CI95'] = f"[{lo:.3f}, {hi:.3f}]"
        k = early[key]; lo, hi = wilson(k, n)
        d['early skip (first behaviour not bend)'] = k / n; d['early skip (first behaviour not bend) CI95'] = f"[{lo:.3f}, {hi:.3f}]"
        d['median_t_detach_s'] = np.nanmedian(tds) if np.any(~np.isnan(tds)) else np.nan
        rows.append(d)
    return rows

def part_C():
    main, allseeds, examples = [], [], {}
    for ci, (lab, q, model, npr) in enumerate(CONDS):
        for s in range(5):
            o = run_cond(1000 * ci + s, 3000, q, model, npr)
            rr = summarise(o, lab, model_type='stochastic gate', seed=1000 * ci + s)
            allseeds.extend(rr)
            if s == 0:
                main.extend(rr); examples[lab] = o
    main = pd.DataFrame(main); allseeds = pd.DataFrame(allseeds)
    sens = allseeds.groupby(['condition', 'scoring'], sort=False)[['full ordered', 'skipped step(s)', 'order reversal']].agg(['min', 'max'])
    sens.columns = [f'{a} {b} (5 seeds)' for a, b in sens.columns]
    main = main.merge(sens.reset_index(), on=['condition', 'scoring'])
    lad = []
    for kd in [0.005, 0.0]:
        for sigma in [0.0, 0.5]:
            for q, ql in [(0.0, 'distributive rate'), (0.3, 'semi-processive mean rate')]:
                for ex in [False, True]:
                    lad.extend(ladder_cond(f"Deterministic ladder, kd={kd}, kp lognormal sigma={sigma}, {ql}, "
                                           f"{'experienced' if ex else 'naive'}", kd, q, ex, sigma))
    lad = pd.DataFrame(lad)
    g = []
    for n_s in [6, 12, 24]:
        thr = n_s - 1
        for kd in [0.0, 0.0025, 0.005, 0.01]:
            for q in [0.0, 0.3, 0.6]:
                rng = np.random.default_rng(int(n_s * 1000 + kd * 1e5 + q * 10))
                ts = np.array([fpt(rng, n_s, thr, 0.03, kd, q, t_max=2e4) for _ in range(1000)])
                ok = ts[~np.isnan(ts)]
                an = np.nan
                if kd == 0 and q == 0:
                    r = 0.03 * (n_s - np.arange(thr)); an = np.sum(1 / r) ** 2 / np.sum(1 / r ** 2)
                g.append(dict(n_sites=n_s, sites_to_detach=thr, transient_states=thr, kd=kd, q=q,
                              frac_detached=len(ok) / len(ts), gamma_shape_ML=stats.gamma.fit(ok, floc=0)[0],
                              shape_moment=ok.mean() ** 2 / ok.var(), shape_analytic_pure_birth=an,
                              median_t_detach_s=np.median(ok)))
    return main, lad, pd.DataFrame(g), examples

# =====================================================================================
# D. Division: savings vs inherited share (pooled access model)
# =====================================================================================
def frac_cross(c, crit=0.5):
    i = np.where(c < crit)[0]
    if not len(i): return np.nan
    i = i[0]
    return 1.0 if i == 0 else i + (c[i - 1] - crit) / (c[i - 1] - c[i])

def div_sav(share, rest_before=1440., rest_after=1440., n=60):
    """Train one session (60 pulses, ISI 1 min); rest 1 d; divide: every layer x share,
    free pool refilled (P_free = 1 - stored); rest 1 d; retrain."""
    m = PooledAccessModel(); c0 = train(m, n=n)
    m.relax(rest_before)
    for L in m.layers: L[1] *= share
    m.P_free = 1.0 - sum(L[1] for L in m.layers)
    m.relax(rest_after); c1 = train(m, n=n)
    return c0, c1, m

def part_D():
    X, sh = 60 * 2e-4, 3e-3
    f = lambda x: x / (x + sh)
    rows = []
    for s in np.round(np.r_[0.0, np.arange(0.1, 1.01, 0.1)], 2):
        c0, c1, _ = div_sav(s)
        n0, n1 = pulses_to_criterion(c0), pulses_to_criterion(c1)
        rows.append(dict(share=s, store_after_division=s * X, readout_f=f(s * X),
                         readout_relative_to_undivided=f(s * X) / f(X),
                         stimuli_to_criterion_first_session=int(n0), stimuli_to_criterion_retraining=int(n1),
                         savings_criterion=1 - n1 / n0,
                         savings_interpolated_criterion=1 - frac_cross(c1) / frac_cross(c0),
                         savings_summed_excess_first10=np.sum(c0[:10] - c1[:10]) / np.sum(c0[:10] - c0[-1])))
    d = pd.DataFrame(rows)
    d['savings_criterion_relative_to_undivided'] = d.savings_criterion / d.savings_criterion.iloc[-1]
    d['savings_interp_relative_to_undivided'] = d.savings_interpolated_criterion / d.savings_interpolated_criterion.iloc[-1]
    return d, sh / X

# =====================================================================================
# Figures
# =====================================================================================
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    apply_figure_style  # provided by the figure-style kernel plugin when run in the analysis kernel
except NameError:
    def apply_figure_style(**k): pass
    def panel_letter(ax, l, **k): ax.text(-0.15, 1.05, l, transform=ax.transAxes, fontweight='bold', fontsize=10)

C_FF, C_FB, C_ACC, C_GREY = '#d95f02', '#7570b3', '#1b9e77', '#8c8c8c'
FLOOR = 1e-12

def fig2(sw, decay, curves, Bsel, acc_sav, path='../results/fig2_theorem_checks_regenerated.png'):
    apply_figure_style(sizes=(8, 7, 6))
    fig = plt.figure(figsize=(7.2, 5.8))
    gt = fig.add_gridspec(1, 4, left=0.08, right=0.98, top=0.93, bottom=0.6, wspace=0.12)
    gb = fig.add_gridspec(1, 3, left=0.08, right=0.98, top=0.42, bottom=0.08, wspace=0.42)
    top = [fig.add_subplot(gt[0, i]) for i in range(4)]
    for i, k in enumerate([1, 3, 10, 30]):
        ax = top[i]
        x = np.clip(sw[f'dev_rec_{k}'].values, FLOOR, None); y = np.clip(sw[f'abs_sav_{k}'].values, FLOOR, None)
        ff = (sw.model == 'CIFF').values
        ax.axvspan(FLOOR / 3, 0.05, color='0.92', lw=0, zorder=0)
        ax.axhline(0.05, ls=':', c=C_GREY, lw=0.8)
        ax.scatter(x[~ff], y[~ff], s=7, c=C_FB, alpha=0.6, lw=0, label='feedback (CNF)')
        ax.scatter(x[ff], y[ff], s=7, c=C_FF, alpha=0.8, lw=0, label='feedforward (CIFF)')
        ax.scatter([FLOOR], [acc_sav], marker='*', s=60, c=C_ACC, zorder=5, label='access model (any delay)')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(FLOOR / 3, 3); ax.set_ylim(FLOOR / 3, 3)
        ax.set_xticks([1e-12, 1e-8, 1e-4, 1]); ax.set_yticks([1e-12, 1e-8, 1e-4, 1])
        n_hit = int(((sw[f'dev_rec_{k}'] < 0.05) & (sw[f'sav_{k}'] > 0.05)).sum())
        n_floor = int(((sw[f'dev_rec_{k}'] < FLOOR) | (sw[f'abs_sav_{k}'] < FLOOR)).sum())
        ax.text(0.14, 0.97, f'{n_hit}/295 in box', transform=ax.transAxes, va='top', fontsize=7)
        ax.text(0.96, 0.04, f'{n_floor} at floor', transform=ax.transAxes, ha='right', fontsize=6, color=C_GREY)
        ax.set_title(f'rest = {k}/$\\mu_1$', loc='left')
        ax.set_xlabel('|probe/naive − 1|')
        if i == 0: ax.set_ylabel('|savings|')
        else: ax.set_yticklabels([])
        panel_letter(ax, 'abcd'[i])
    top[0].legend(loc='center left', bbox_to_anchor=(0.0, 0.42), frameon=False, fontsize=6, handletextpad=0.2, borderaxespad=0.1)
    # (e) decay rate check
    from matplotlib.ticker import NullFormatter
    ax = fig.add_subplot(gb[0, 0])
    lim = [2e-4, 4e-3]; ax.plot(lim, lim, c=C_GREY, lw=0.8, ls='--')
    for _, r in decay.iterrows():
        col = C_FF if r.model == 'CIFF' else C_FB
        ax.scatter(r.slowest_nonzero_rate, r.measured_savings_decay, c=col, s=25, zorder=3)
        ax.annotate(f"{'feedforward' if r.model=='CIFF' else 'feedback'}\nratio {r.ratio:.4f}",
                    (r.slowest_nonzero_rate, r.measured_savings_decay), xytext=(6, -14), textcoords='offset points', fontsize=6)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xticks([3e-4, 1e-3, 3e-3]); ax.set_xticklabels(['3×10⁻⁴', '10⁻³', '3×10⁻³']); ax.set_yticks([3e-4, 1e-3, 3e-3]); ax.set_yticklabels(['3×10⁻⁴', '10⁻³', '3×10⁻³'])
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('predicted rate $\\mu_1$'); ax.set_ylabel('measured savings decay rate')
    ax.set_title('Linear read-out: rate $\\mu_1$', loc='left'); panel_letter(ax, 'e')
    # (f) Hill read-out, deficit vs savings decay
    ax = fig.add_subplot(gb[0, 1])
    shades = {1.0: '#c6dbef', 2.0: '#6baed6', 4.0: '#08519c'}
    for h in [1.0, 2.0, 4.0]:
        t, D, S = curves[h]
        ax.plot(t, D, c=shades[h], lw=1.2, label=f'probe deficit, h={h:g}')
    t, D, S = curves[4.0]
    ax.plot(t, S, c='k', lw=1.4, ls='--', label='savings, h=4')
    ax.set_yscale('log'); ax.set_ylim(1e-20, 3); ax.set_xlim(0, 12.3)
    ax.set_yticks([1e-20, 1e-15, 1e-10, 1e-5, 1])
    ax.set_xlabel('rest ($\\tau_2$ = 1/$\\mu_1$)'); ax.set_ylabel('effect size')
    ax.set_title('Hill read-out: deficit at $h\\mu_1$', loc='left')
    ax.legend(frameon=False, fontsize=6, loc='lower left', handlelength=1.5); panel_letter(ax, 'f')
    # (g) savings time course in the near-recovered sets vs access model
    ax = fig.add_subplot(gb[0, 2])
    ks = np.array([1, 3, 10, 30]); sub = sw[Bsel]
    for _, r in sub.iterrows():
        ax.plot(ks, np.clip([abs(r[f'sav_{k}']) for k in ks], FLOOR, None), c=C_FF, lw=0.6, alpha=0.6, marker='o', ms=2)
    kk = np.linspace(1, 12, 50); ax.plot(kk, 0.28 * np.exp(-(kk - 1)), c='k', lw=0.9, ls=':')
    ax.text(5.5, 0.28 * np.exp(-4.5) * 3, '$\\propto e^{-\\mu_1\\tau}$', fontsize=7)
    ax.axhline(acc_sav, c=C_ACC, lw=1.5); ax.text(30, acc_sav * 1.6, 'access model', color=C_ACC, ha='right', fontsize=7)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(FLOOR / 3, 5); ax.set_xticks([1, 3, 10, 30]); ax.set_xticklabels(['1', '3', '10', '30'])
    ax.set_yticks([1e-12, 1e-8, 1e-4, 1])
    ax.set_xlabel('rest (1/$\\mu_1$)'); ax.set_ylabel('|savings|')
    ax.set_title('Savings time course', loc='left'); panel_letter(ax, 'g')
    fig.savefig(path, dpi=300, bbox_inches='tight'); plt.close(fig)

def gate_path(rng, q, mult, A0=0, t_max=200.0):
    A, t, T, Y = A0, 0.0, [0.0], [A0]
    while t < t_max and A < 11:
        ru, rd = 0.03 * mult * (12 - A), 0.005 * A; R = ru + rd
        t += rng.exponential(1 / R)
        if rng.random() < ru / R: A = min(12, A + 1 + (rng.geometric(0.5) if (q > 0 and rng.random() < q) else 0))
        else: A -= 1
        T.append(t); Y.append(A)
    return np.array(T), np.array(Y)

def fig4(main, lad, gam, examples, path='../results/fig5_hierarchy_regenerated.png'):
    apply_figure_style(sizes=(8, 7, 6))
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.55)
    C_N, C_E = '#4d4d4d', '#e7298a'
    # (a) example gate trajectories
    ax = fig.add_subplot(gs[0, 0]); rng = np.random.default_rng(11)
    for lab, mult, col in [('naive', 1.0, C_N), ('experienced', 1.87, C_E)]:
        for j in range(2):
            T, Y = gate_path(rng, 0.0, mult); ax.step(T, Y, where='post', c=col, lw=0.8, alpha=0.9, label=lab if j == 0 else None)
    for th, nm in zip(THETA, ['bend', 'cilia rev.', 'contract', 'detach']):
        ax.axhline(th, c=C_GREY, lw=0.5, ls=':'); ax.text(198, th + 0.25, nm, fontsize=6, ha='right', va='bottom', color=C_GREY)
    ax.set_xlim(0, 200); ax.set_ylim(-0.5, 12.5)
    ax.set_xlabel('time in irritant (s)'); ax.set_ylabel('gate depth A (sites)')
    ax.set_title('Store raises kinase rate', loc='left'); ax.legend(frameon=False, fontsize=6, loc='lower right'); panel_letter(ax, 'a')
    # (b) sequence fractions, with vs without 2 s filter
    ax = fig.add_subplot(gs[0, 1:3])
    conds = [('Distributive, naive', 'distrib.\nnaive'),
             ('Distributive, experienced (v2: store sets kinase rate, 1 prior episode)', 'distrib.\nexperienced'),
             ('Semi-processive, naive', 'semi-proc.\nnaive'),
             ('Semi-processive, experienced (v2: store sets kinase rate, 1 prior episode)', 'semi-proc.\nexperienced')]
    classes = [('full ordered', '#1b9e77'), ('skipped step(s)', '#d95f02'), ('order reversal', '#7570b3')]
    for ci, (cond, _) in enumerate(conds):
        for kj, (cl, col) in enumerate(classes):
            for fi, (scoring, mk) in enumerate([('2 s filter', 'o'), ('no filter', 's')]):
                r = main[(main.condition == cond) & (main.scoring == scoring)].iloc[0]
                lo, hi = [float(v) for v in r[cl + ' CI95'].strip('[]').split(',')]
                xpos = ci + (kj - 1) * 0.25 + (fi - 0.5) * 0.09
                ax.errorbar(xpos, r[cl], yerr=[[r[cl] - lo], [hi - r[cl]]], fmt=mk, ms=3.5, c=col,
                            mfc=col if fi == 0 else 'white', lw=0.8, capsize=0)
    ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in conds]); ax.set_ylim(-0.03, 1.0)
    ax.set_ylabel('fraction of trials (n = 3000)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=col, marker='o', ls='', ms=4, label=cl) for cl, col in classes] + \
        [Line2D([], [], c='k', marker='o', ls='', ms=4, label='2 s dwell filter'),
         Line2D([], [], c='k', marker='s', mfc='white', ls='', ms=4, label='no filter')]
    ax.legend(handles=h, frameon=False, fontsize=6, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.02), columnspacing=0.8, handletextpad=0.1)
    ax.set_title('Distributive skips exist only under the dwell filter', loc='left', pad=12); panel_letter(ax, 'b')
    # (c) deterministic ladder
    ax = fig.add_subplot(gs[1, 0])
    labs = [('Deterministic ladder, kd=0.0, kp lognormal sigma=0.5, semi-processive mean rate, naive', 'ladder\nnaive'),
            ('Deterministic ladder, kd=0.0, kp lognormal sigma=0.5, semi-processive mean rate, experienced', 'ladder\nexper.')]
    stoch = [('Semi-processive, naive', 'stoch.\nnaive'), ('Semi-processive, experienced (v2: store sets kinase rate, 1 prior episode)', 'stoch.\nexper.')]
    for i, (cond, _) in enumerate(labs + stoch):
        src = lad if i < 2 else main
        for kj, (cl, col) in enumerate(classes[1:]):
            for fi, (scoring, mk) in enumerate([('2 s filter', 'o'), ('no filter', 's')]):
                r = src[(src.condition == cond) & (src.scoring == scoring)].iloc[0]
                ax.plot(i + (kj - 0.5) * 0.3 + (fi - 0.5) * 0.1, r[cl], mk, c=col, mfc=col if fi == 0 else 'white', ms=3.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([l[1] for l in labs + stoch]); ax.set_ylim(-0.03, 0.6)
    ax.set_ylabel('fraction skipped / reversed')
    ax.set_title('Ladder: no reversals', loc='left'); panel_letter(ax, 'c')
    # (d) gamma shape sweep
    ax = fig.add_subplot(gs[1, 1])
    ncol = {6: '#a6bddb', 12: '#3690c0', 24: '#034e7b'}; ls = {0.0: '-', 0.3: '--', 0.6: ':'}
    for n_s in [6, 12, 24]:
        for q in [0.0, 0.3, 0.6]:
            g = gam[(gam.n_sites == n_s) & (gam.q == q)]
            ax.plot(g.kd * 1e3, g.gamma_shape_ML, ls=ls[q], c=ncol[n_s], marker='o', ms=2.5, lw=1)
        ax.axhline(n_s - 1, c=ncol[n_s], lw=0.6, alpha=0.6)
        ax.text(10.2, (n_s - 1) * 1.06, f'{n_s} sites ({n_s-1} steps)', fontsize=6, ha='right', va='bottom', color=ncol[n_s])
    ax.set_yscale('log'); ax.set_ylim(1, 32); ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(['1', '2', '5', '10', '20'])
    ax.set_xlim(-0.5, 10.2); ax.set_xlabel('phosphatase rate $k_d$ (10$^{-3}$ s$^{-1}$)'); ax.set_ylabel('fitted gamma shape')
    h = [Line2D([], [], c='k', ls=ls[q], label=f'q = {q:g}') for q in ls]
    ax.legend(handles=h, frameon=False, fontsize=6, ncol=3, loc='upper left', bbox_to_anchor=(0.0, 0.86), handlelength=1.6, columnspacing=0.6)
    ax.set_title('Shape ≪ step count', loc='left'); panel_letter(ax, 'd')
    # (e) detachment-time distributions
    ax = fig.add_subplot(gs[1, 2])
    for cond, col, lsx, nm in [('Distributive, naive', C_N, '-', 'naive, distrib.'),
                               ('Distributive, experienced (v2: store sets kinase rate, 1 prior episode)', C_E, '-', 'exper., distrib.'),
                               ('Semi-processive, naive', C_N, '--', 'naive, semi-proc.'),
                               ('Semi-processive, experienced (v2: store sets kinase rate, 1 prior episode)', C_E, '--', 'exper., semi-proc.')]:
        td = np.sort([r['t_detach'] for r in examples[cond] if not np.isnan(r['t_detach'])])
        ax.plot(td, np.arange(1, len(td) + 1) / len(examples[cond]), c=col, ls=lsx, lw=1.1, label=nm)
    ax.set_xscale('log'); ax.set_xlim(2, 600); ax.set_xticks([10, 30, 100, 300]); ax.set_xticklabels(['10', '30', '100', '300'])
    ax.set_xlabel('time to detachment (s)'); ax.set_ylabel('cumulative fraction')
    hh = [Line2D([], [], c=C_N, label='naive'), Line2D([], [], c=C_E, label='experienced'),
          Line2D([], [], c='k', ls='-', label='distributive'), Line2D([], [], c='k', ls='--', label='semi-proc.')]
    ax.legend(handles=hh, frameon=False, fontsize=6, loc='upper left', handlelength=1.2, borderaxespad=0.1); ax.set_title('Experience speeds detachment', loc='left'); panel_letter(ax, 'e')
    fig.savefig(path, dpi=300, bbox_inches='tight'); plt.close(fig)

# =====================================================================================
def main():
    sw = pd.read_csv('../data/eckert_sweep_mu1.csv'); decay = pd.read_csv('../data/decay_rate_check.csv')
    A_rates, curves, A_inter = part_A()
    B, tc, Bsel = part_B(sw)
    acc = [(d, *excess_savings(AccessModel, d * 1440.), *excess_savings(PooledAccessModel, d * 1440.)) for d in [1, 7, 30, 365]]
    acc = pd.DataFrame(acc, columns=['rest_days', 'single_store_savings', 'single_store_probe_dev', 'pooled_savings', 'pooled_probe_dev'])
    hmain, lad, gam, examples = part_C()
    D, half_share = part_D()
    A_rates.to_csv('../results/theorem2_degenerate_rates.csv', index=False); A_inter.to_csv('../results/decaymodel_intermediate_delays.csv', index=False)
    B.to_csv('../results/sweep_all_delays_counts.csv', index=False); acc.to_csv('../results/access_model_reference_savings.csv', index=False)
    pd.concat([hmain, lad], ignore_index=True).to_csv('../results/hierarchy_v2_summary.csv', index=False)
    gam.to_csv('../results/hierarchy_gamma_shape_sweep.csv', index=False); D.to_csv('../results/division_share_curve.csv', index=False)
    fig2(sw, decay, curves, Bsel, acc.single_store_savings.iloc[0])
    fig4(hmain, lad, gam, examples)
    return dict(A_rates=A_rates, A_inter=A_inter, B=B, tc=tc, acc=acc, hmain=hmain, lad=lad, gam=gam, D=D,
                half_share=half_share, examples=examples, sw=sw, Bsel=Bsel)

if __name__ == '__main__':
    main()
