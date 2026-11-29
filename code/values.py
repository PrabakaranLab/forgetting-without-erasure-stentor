"""Build the @@key@@ -> value dictionary for theorem_v2.md and corrections.md from saved CSVs."""
import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import numpy as np, pandas as pd, ast

def build():
    Ar = pd.read_csv('../results/theorem2_degenerate_rates.csv'); Ai = pd.read_csv('../results/decaymodel_intermediate_delays.csv')
    Bt = pd.read_csv('../results/sweep_all_delays_counts.csv'); gm = pd.read_csv('../results/hierarchy_gamma_shape_sweep.csv')
    dv = pd.read_csv('../results/division_share_curve.csv'); acc = pd.read_csv('../results/access_model_reference_savings.csv')
    dec = pd.read_csv('../data/decay_rate_check.csv'); sw = pd.read_csv('../data/eckert_sweep_mu1.csv'); hz = pd.read_csv('../results/hierarchy_v2_summary.csv')
    V = {}
    ar = lambda h, w, c: Ar[(Ar.hill_h == h) & (Ar.window_tau2 == w)][c].iloc[0]
    for h, t in [(1.0, 'h1'), (2.0, 'h2'), (4.0, 'h4')]:
        V[t + 'D'] = f"{ar(h, '4-12', 'deficit_rate_over_mu1'):.4f}"; V[t + 'S'] = f"{ar(h, '4-12', 'savings_rate_over_mu1'):.4f}"
        V[t + 'r'] = f"{ar(h, '4-12', 'ratio'):.4f}"
    V['h4r8'] = f"{ar(4.0, '8-12', 'ratio'):.4f}"; V['h4r28'] = f"{ar(4.0, '2-8', 'ratio'):.4f}"
    V['h4S28'] = f"{ar(4.0, '2-8', 'savings_rate_over_mu1'):.4f}"
    for _, r in Ai.iterrows():
        k = f"{r.rest_days:g}"
        V['dev_' + k] = f"{r.probe_deviation:.4f}" if r.probe_deviation >= 1e-3 else f"{r.probe_deviation:.1e}"
        V['csav_' + k] = f"{r.savings_criterion:.1f}"
    def bt(k, thr, eff, c='n_sets'):
        return Bt[(Bt.rest_over_mu1 == k) & (Bt.probe_within == thr) & (Bt.effect == eff)][c].iloc[0]
    for k in [1, 3, 10, 30]:
        for thr, t in [(0.05, '5'), (0.02, '2')]:
            V[f's{k}_{t}'] = str(bt(k, thr, 'savings > 0.05'))
            m = bt(k, thr, 'savings > 0.05', 'max_effect'); V[f'smax{k}_{t}'] = '–' if pd.isna(m) else f"{m:.3f}"
            V[f'k{k}_{t}'] = str(bt(k, thr, '|key effect| > 0.05'))
            m = bt(k, thr, '|key effect| > 0.05', 'max_effect'); V[f'kmax{k}_{t}'] = '–' if pd.isna(m) else f"{m:.3f}"
            V[f'near{k}_{t}'] = str(bt(k, thr, 'savings > 0.05', 'n_probe_within'))
    kd1 = ast.literal_eval(bt(1, 0.05, 'savings > 0.05', 'kinds').replace('np.int64(', '').replace(')', ''))
    kd3 = ast.literal_eval(bt(3, 0.05, 'savings > 0.05', 'kinds').replace('np.int64(', '').replace(')', ''))
    nm = {'joint': 'jointly sampled', 'OAT': 'one-at-a-time extremes', 'published': 'published'}
    V['kinds1'] = ', '.join(f"{v} {nm[k]}" for k, v in kd1.items()); V['kinds3'] = ', '.join(f"{v} {nm[k]}" for k, v in kd3.items())
    sel = (sw.dev_rec_1 < 0.05) & (sw.sav_1 > 0.05); sub = sw[sel]
    r31 = sub.sav_3 / sub.sav_1
    V.update(r31=f"{r31.median():.3f}", r31lo=f"{r31.min():.3f}", r31hi=f"{r31.max():.3f}", e2=f"{np.exp(-2):.3f}")
    s3 = sw[(sw.dev_rec_3 < 0.05) & (sw.sav_3 > 0.05)]; r103 = s3.sav_10 / s3.sav_3
    V.update(r103=f"{r103.median():.5f}", r103lo=f"{r103.min():.5f}", r103hi=f"{r103.max():.5f}", e7=f"{np.exp(-7):.5f}")
    plat = sub[sub.sav_30 < -1e-3]; pr = plat.sav_30.abs() / plat.dev_rec_30
    V.update(plat_lo=f"{pr.min():.2f}", plat_hi=f"{pr.max():.2f}", plat_n=str(len(plat)))
    V['n_floor30'] = str(int(((sw.dev_rec_30 < 1e-12) | (sw.abs_sav_30 < 1e-12)).sum()))
    V['ffr'] = f"{dec.ratio.iloc[0]:.4f}"; V['fbr'] = f"{dec.ratio.iloc[1]:.4f}"
    V['acc1'] = f"{acc.single_store_savings.iloc[0]:.3f}"; V['acc2'] = f"{acc.pooled_savings.iloc[0]:.3f}"
    # ---- hierarchy
    st = hz[hz.model_type == 'stochastic gate']; lad = hz[hz.model_type == 'deterministic ladder']
    def hv(cond, scoring, col, nd=3):
        x = st[(st.condition == cond) & (st.scoring == scoring)][col].iloc[0]
        return x if isinstance(x, str) else f"{x:.{nd}f}"
    C = {'dn': 'Distributive, naive', 'sn': 'Semi-processive, naive',
         'd1': 'Distributive, experienced (v1: A0=4 by hand)', 's1': 'Semi-processive, experienced (v1: A0=4 by hand)',
         'dr': 'Distributive, experienced (v2: store sets kinase rate, 1 prior episode)',
         'sr': 'Semi-processive, experienced (v2: store sets kinase rate, 1 prior episode)',
         'dr3': 'Distributive, experienced (v2: store sets kinase rate, 3 prior episodes)',
         'sr3': 'Semi-processive, experienced (v2: store sets kinase rate, 3 prior episodes)',
         'do': 'Distributive, experienced (v2: store sets silent resting offset, 1 prior)',
         'so': 'Semi-processive, experienced (v2: store sets silent resting offset, 1 prior)'}
    cls = {'full': 'full ordered', 'skip': 'skipped step(s)', 'rev': 'order reversal', 'early': 'early skip (first behaviour not bend)'}
    for ck, cond in C.items():
        for sk, scoring in [('f', '2 s filter'), ('n', 'no filter')]:
            for kk, col in cls.items():
                V[f'{ck}_{sk}_{kk}'] = hv(cond, scoring, col); V[f'{ck}_{sk}_{kk}CI'] = hv(cond, scoring, col + ' CI95')
            for kk, col in [('full', 'full ordered'), ('skip', 'skipped step(s)'), ('rev', 'order reversal')]:
                V[f'{ck}_{sk}_{kk}lo'] = hv(cond, scoring, f'{col} min (5 seeds)'); V[f'{ck}_{sk}_{kk}hi'] = hv(cond, scoring, f'{col} max (5 seeds)')
        V[f'{ck}_med'] = hv(cond, '2 s filter', 'median_t_detach_s', 1); V[f'{ck}_gam'] = hv(cond, '2 s filter', 'gamma_shape_ML', 2)
        V[f'{ck}_mom'] = hv(cond, '2 s filter', 'gamma_shape_moment', 2); V[f'{ck}_S'] = hv(cond, '2 s filter', 'median_S', 3)
    spans = []
    for c in ['full ordered', 'skipped step(s)', 'order reversal']:
        spans.append((st[f'{c} max (5 seeds)'] - st[f'{c} min (5 seeds)']).max())
    V['seedspan'] = f"{max(spans):.3f}"
    def lv(sub, scoring, col):
        r = lad[lad.condition.str.contains(sub, regex=False) & (lad.scoring == scoring)]
        return r[col]
    V['lad_rev_max'] = f"{lad['order reversal'].max():.3f}"
    V['lad_skip_nf_max'] = f"{lad[lad.scoring == 'no filter']['skipped step(s)'].max():.3f}"
    V['lad_skip_f_max'] = f"{lad[lad.scoring == '2 s filter']['skipped step(s)'].max():.3f}"
    q = lambda s, sc, col: lad[(lad.condition == s) & (lad.scoring == sc)][col].iloc[0]
    L = 'Deterministic ladder, kd={}, kp lognormal sigma={}, {}, {}'
    V['lad_nodet_naive'] = f"{q(L.format(0.005, 0.0, 'distributive rate', 'naive'), 'no filter', 'no detachment'):.3f}"
    V['lad_nodet_sig'] = f"{q(L.format(0.005, 0.5, 'distributive rate', 'naive'), 'no filter', 'no detachment'):.3f}"
    V['lad_k0_sexp_skipf'] = f"{q(L.format(0.0, 0.5, 'semi-processive mean rate', 'experienced'), '2 s filter', 'skipped step(s)'):.3f}"
    V['lad_k0_sexp_skipfCI'] = q(L.format(0.0, 0.5, 'semi-processive mean rate', 'experienced'), '2 s filter', 'skipped step(s) CI95')
    V['lad_k5_sexp_skipf'] = f"{q(L.format(0.005, 0.5, 'semi-processive mean rate', 'experienced'), '2 s filter', 'skipped step(s)'):.3f}"
    V['Astar'] = f"{12 * 0.03 / 0.035:.2f}"
    # ---- gamma sweep
    g = lambda n, kd, qq, c='gamma_shape_ML': gm[(gm.n_sites == n) & np.isclose(gm.kd, kd) & np.isclose(gm.q, qq)][c].iloc[0]
    V.update(g12_0=f"{g(12, 0, 0):.2f}", g12_0an=f"{g(12, 0, 0, 'shape_analytic_pure_birth'):.2f}", g12_5=f"{g(12, .005, 0):.2f}",
             g12_5q3=f"{g(12, .005, .3):.2f}", g12_5q6=f"{g(12, .005, .6):.2f}", g6_5=f"{g(6, .005, 0):.2f}", g24_5=f"{g(24, .005, 0):.2f}",
             g24_10=f"{g(24, .01, 0):.2f}", g24_0=f"{g(24, 0, 0):.2f}", g24_0an=f"{g(24, 0, 0, 'shape_analytic_pure_birth'):.2f}",
             g6_0=f"{g(6, 0, 0):.2f}", gmin=f"{gm.gamma_shape_ML.min():.2f}", gmax=f"{gm.gamma_shape_ML.max():.2f}",
             mom_le_states=str(bool((gm.shape_moment <= gm.transient_states).all())))
    # ---- division
    d = lambda s, c: dv[np.isclose(dv.share, s)][c].iloc[0]
    for s in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]:
        t = f"{int(round(s * 10))}"
        V[f'dc{t}'] = f"{d(s, 'savings_criterion'):.3f}"; V[f'di{t}'] = f"{d(s, 'savings_interpolated_criterion'):.3f}"
        V[f'de{t}'] = f"{d(s, 'savings_summed_excess_first10'):.3f}"; V[f'dn{t}'] = str(int(d(s, 'stimuli_to_criterion_retraining')))
        V[f'df{t}'] = f"{d(s, 'readout_relative_to_undivided'):.3f}"
    V['d_ret_crit'] = f"{d(0.5, 'savings_criterion') / d(1.0, 'savings_criterion'):.3f}"
    V['d_ret_int'] = f"{d(0.5, 'savings_interpolated_criterion') / d(1.0, 'savings_interpolated_criterion'):.3f}"
    V['d_ret_exc'] = f"{d(0.5, 'savings_summed_excess_first10') / d(1.0, 'savings_summed_excess_first10'):.3f}"
    V['d_corr'] = f"{np.corrcoef(dv.readout_f, dv.savings_interpolated_criterion)[0, 1]:.3f}"
    V['d_n0'] = str(int(d(1.0, 'stimuli_to_criterion_first_session')))
    V['d_halfshare'] = f"{3e-3 / (60 * 2e-4):.2f}"
    return V

def fill(t, V):
    for k in sorted(V, key=len, reverse=True):
        t = t.replace('@@' + k + '@@', str(V[k]))
    assert '@@' not in t, t[t.index('@@') - 80:t.index('@@') + 80]
    return t
