"""
Stochastic single-cell versions of the access model (A) and the decaying-memory
model (D) for Stentor habituation, built on the two-state (responsive R /
habituated H) description of Rajan et al. 2023 (Curr Biol 33:241).

Time unit: minutes. Each cell carries a deterministic internal drive E(t) and a
latent binary state. The state switches in CONTINUOUS time (Rajan 2023: switching
occurs between stimuli, not only at stimulus arrival) with hazards

    k_f(t) = kf * x^h / (1 + x^h)          R -> H   (habituation)
    k_b(t) = kb * 1   / (1 + x^h)          H -> R   (recovery)
    x      = E(t) / K(u),   K(u) = K0 * u**gamma

u is the force of the test stimulus of the protocol (stronger stimuli need a
larger drive to be ignored). On each stimulus a cell contracts with probability
P1 (state R) or P2_i (state H); P2_i is drawn per cell from a Beta distribution
with mean P2 and CV = 0.7 (Rajan 2023 Poisson-mixture estimate).

Drives (the only part that differs between the models):
  A (access):   S <- 1 - (1-S)*exp(-u*w) on each stimulus with u >= u_write; S never decays.
                G <- G + c*(1-G) on every band-matched stimulus; dG/dt = -G/tau_g.
                E = G * S.
  D (decaying): m1 <- 1 - (1-m1)*exp(-u*a1); m2 <- 1 - (1-m2)*exp(-u*a2*m1) on each stimulus;
                dm1/dt = -m1/tau1, dm2/dt = -m2/tau2.  E = m1 + m2.
  A2 (access, two-timescale gate): S as in A; g1 <- g1 + c(1-g1), g2 <- g2 + c*g1*(1-g2);
                both gate layers close at rest (tau_g1, tau_g2); E = (g1 + g2) * S.
                Same number of model-specific parameters as D (4).
Division (optional event): S (A, A2) or m1, m2 (D) multiplied by the inherited share.
The Hill exponent h of the hazards is a free shared parameter (default 4 if absent).
Fitting: predict() -> residuals() -> chi2(); targets in TARGETS (see published_targets.csv).
Set env SM_EXCLUDE=key1,key2 to drop targets (leave-one-out diagnostics).

Population expectations are computed exactly with the master equation for the
two-state chain (E is deterministic given the protocol), so fitting has no
Monte-Carlo noise; single-cell trajectories use the same hazard arrays.
"""
import numpy as np

H_HILL = 4.0
CV_P2 = 0.7

# ---------------------------------------------------------------- protocols
def pulses(t0, n, isi, u=1.0):
    return [(t0 + k * isi, u) for k in range(n)]

# ---------------------------------------------------------------- drives
class AccessDrive:
    names = ["w", "c", "tau_g"]
    def __init__(self, w, c, tau_g, u_write=0.5):
        self.w, self.c, self.tau_g, self.u_write = w, c, tau_g, u_write
        self.S = 0.0; self.G = 0.0
    def E(self): return self.G * self.S
    def pulse(self, u):
        if u >= self.u_write: self.S = 1.0 - (1.0 - self.S) * np.exp(-u * self.w)
        self.G += self.c * (1 - self.G)
    def relax(self, dt): self.G *= np.exp(-dt / self.tau_g)
    def divide(self, share): self.S *= share
    def E_mid(self, dt):  # drive at the midpoint of a relaxation step
        return self.G * np.exp(-0.5 * dt / self.tau_g) * self.S

class DecayDrive:
    names = ["a1", "a2", "tau1", "tau2"]
    def __init__(self, a1, a2, tau1, tau2):
        self.a1, self.a2, self.tau1, self.tau2 = a1, a2, tau1, tau2
        self.m1 = 0.0; self.m2 = 0.0
    def E(self): return self.m1 + self.m2
    def pulse(self, u):
        self.m1 = 1.0 - (1.0 - self.m1) * np.exp(-u * self.a1)
        self.m2 = 1.0 - (1.0 - self.m2) * np.exp(-u * self.a2 * self.m1)
    def relax(self, dt):
        self.m1 *= np.exp(-dt / self.tau1); self.m2 *= np.exp(-dt / self.tau2)
    def divide(self, share): self.m1 *= share; self.m2 *= share
    def E_mid(self, dt):
        return self.m1 * np.exp(-0.5 * dt / self.tau1) + self.m2 * np.exp(-0.5 * dt / self.tau2)

class AccessDrive2:
    """Access model with a two-timescale gate (A2). Store S as in A (never decays).
    Gate g1 opened by every band-matched stimulus, g2 opened through g1 (mirrors
    the m1 -> m2 cascade of D); both gate layers close at rest. E = (g1 + g2) * S."""
    names = ["w", "c", "tau_g1", "tau_g2"]
    def __init__(self, w, c, tau_g1, tau_g2, u_write=0.5):
        self.w, self.c, self.t1, self.t2, self.u_write = w, c, tau_g1, tau_g2, u_write
        self.S = 0.0; self.g1 = 0.0; self.g2 = 0.0
    def E(self): return (self.g1 + self.g2) * self.S
    def pulse(self, u):
        if u >= self.u_write: self.S = 1.0 - (1.0 - self.S) * np.exp(-u * self.w)
        self.g1 += self.c * (1 - self.g1)
        self.g2 += self.c * self.g1 * (1 - self.g2)
    def relax(self, dt):
        self.g1 *= np.exp(-dt / self.t1); self.g2 *= np.exp(-dt / self.t2)
    def divide(self, share): self.S *= share
    def E_mid(self, dt):
        return (self.g1 * np.exp(-0.5 * dt / self.t1) + self.g2 * np.exp(-0.5 * dt / self.t2)) * self.S

SHARED = ["P1", "P2", "kf", "kb", "K0", "gamma", "u_VH", "h"]

def make_drive(model, p):
    if model == "A": return AccessDrive(p["w"], p["c"], p["tau_g"])
    if model == "A2": return AccessDrive2(p["w"], p["c"], p["tau_g1"], p["tau_g2"])
    return DecayDrive(p["a1"], p["a2"], p["tau1"], p["tau2"])

# ---------------------------------------------------------------- core driver
def run_drive(model, p, stim, t_end, u_test=1.0, events=(), dt_max=0.05,
              drive=None, rest_growth=1.15):
    """Return per-substep arrays (dt, kf, kb), the substep index at which each
    stimulus occurs, and the drive object at t_end.
    stim: list of (time, force). events: list of (time, share) divisions.
    Substeps are <= dt_max while stimuli are close, and grow geometrically
    during long rests (rates change smoothly there)."""
    d = drive if drive is not None else make_drive(model, p)
    K = p["K0"] * u_test ** p["gamma"]
    ev = sorted([(t, 0, u) for t, u in stim] + [(t, 1, s) for t, s in events])
    ev.append((t_end, 2, None))
    DT, KF, KB, idx = [], [], [], []
    t = 0.0
    for te, kind, val in ev:
        h = dt_max
        while t < te - 1e-12:
            dt = min(h, te - t)
            x = (d.E_mid(dt) / K) ** p.get("h", H_HILL)
            DT.append(dt); KF.append(p["kf"] * x / (1 + x)); KB.append(p["kb"] / (1 + x))
            d.relax(dt); t += dt
            h = min(h * rest_growth, 30.0) if (te - t) > 5 else dt_max
        if kind == 0: idx.append(len(DT)); d.pulse(val)
        elif kind == 1: d.divide(val)
    return np.array(DT), np.array(KF), np.array(KB), np.array(idx, int), d

# ---------------------------------------------------------------- master equation
def master(DT, KF, KB, pR0=1.0):
    """P(state R) at the START of every substep (length len(DT)+1)."""
    pR = np.empty(len(DT) + 1); pR[0] = pR0
    lam = KF + KB
    with np.errstate(invalid="ignore", divide="ignore"):
        eq = np.where(lam > 0, KB / lam, 1.0)
    dec = np.exp(-lam * DT)
    for j in range(len(DT)):
        pR[j + 1] = eq[j] + (pR[j] - eq[j]) * dec[j]
    return pR

def first_passage(DT, KF):
    """Survival in R (no back transitions) at substep starts and the cumulative time."""
    S = np.concatenate([[1.0], np.exp(-np.cumsum(KF * DT))])
    T = np.concatenate([[0.0], np.cumsum(DT)])
    return T, S

def p_contract(pR, idx, P1, P2):
    return pR[idx] * P1 + (1 - pR[idx]) * P2

# ---------------------------------------------------------------- stochastic cells
def simulate_cells(DT, KF, KB, idx, P1, P2, n_cells, rng, pR0=1.0, cv=CV_P2):
    """Latent-state trajectories and binary contractions for n_cells cells.
    Returns state at each stimulus (n_cells x n_stim, 1 = responsive) and
    contractions (same shape)."""
    var = (cv * P2) ** 2
    if P2 > 0 and var < P2 * (1 - P2):
        nu = P2 * (1 - P2) / var - 1
        P2i = rng.beta(P2 * nu, (1 - P2) * nu, n_cells)
    else:
        P2i = np.full(n_cells, P2)
    state = rng.random(n_cells) < pR0
    pf = 1 - np.exp(-KF * DT); pb = 1 - np.exp(-KB * DT)
    st_at = np.zeros((n_cells, len(idx)), bool)
    stim_pos = {j: k for k, j in enumerate(idx)}
    for j in range(len(DT) + 1):
        if j in stim_pos: st_at[:, stim_pos[j]] = state
        if j == len(DT): break
        r = rng.random(n_cells)
        state = np.where(state, r >= pf[j], r < pb[j])
    pc = np.where(st_at, P1, P2i[:, None])
    contr = rng.random(pc.shape) < pc
    return st_at, contr, P2i

# ================================================================ fitting layer
from scipy.optimize import curve_fit
U_H = 5.3 / 4.0     # Rajan 2023 high/low swing ratio (force assumed proportional to swing)

def one_phase_decay_fit(t, y):
    f = lambda t, y0, pl, k: (y0 - pl) * np.exp(-k * t) + pl
    try:
        (y0, pl, k), _ = curve_fit(f, t, y, p0=[y[0], y[-1], 0.1], bounds=([0, 0, 1e-4], [1, 1, 50]), maxfev=5000)
    except Exception:
        return np.nan, np.nan
    return np.log(2) / k, pl

def one_phase_assoc_fit(t, y):
    f = lambda t, y0, pl, k: y0 + (pl - y0) * (1 - np.exp(-k * t))
    try:
        (y0, pl, k), _ = curve_fit(f, t, y, p0=[y[0], y[-1], 0.1], bounds=([0, 0, 1e-4], [1, 1, 50]), maxfev=5000)
    except Exception:
        return np.nan, np.nan
    return np.log(2) / k, pl

def observed_switch(DT, KF, KB, idx, pR0=1.0):
    """Exact probability that the FIRST stimulus at which the cell is in state H
    is stimulus k (k = 1..n_stim), with back transitions allowed between stimuli
    (the cell may flicker H->R unobserved). This is the model analogue of the
    Rajan 2023 step time. Returns q (length n_stim) and the substep start times."""
    lam = KF + KB
    with np.errstate(invalid="ignore", divide="ignore"):
        eq = np.where(lam > 0, KB / lam, 1.0)
    e = np.exp(-lam * DT)
    PRR = eq + (1 - eq) * e; PHR = eq * (1 - e)
    r, h = pR0, 1 - pR0
    stim = set(idx.tolist()); q = []
    for j in range(len(DT) + 1):
        if j in stim: q.append(h); h = 0.0
        if j == len(DT): break
        r, h = r * PRR[j] + h * PHR[j], r * (1 - PRR[j]) + h * (1 - PHR[j])
    T = np.concatenate([[0.0], np.cumsum(DT)])
    return np.array(q), T

def fpt_stats(DT, KF, KB, idx, isi, n_max):
    """Statistics of the observed switch stimulus number k (1-based) within the
    first n_max stimuli: mean, CV (conditional on switching), median time (min),
    probability of switching."""
    q, T = observed_switch(DT, KF, KB, idx)
    q = q[:n_max]; tot = q.sum()
    if tot < 1e-9: return dict(mean=np.inf, cv=np.nan, t_med=np.inf, p_switch=0.0, cum=np.cumsum(q))
    k = np.arange(1, len(q) + 1); w = q / tot
    m = (w * k).sum(); sd = np.sqrt((w * (k - m) ** 2).sum())
    cum = np.cumsum(q)
    t_stim = T[idx[:n_max]]
    t_med = np.interp(0.5, cum, t_stim) if cum[-1] >= 0.5 else np.inf
    return dict(mean=m, cv=sd / m, t_med=t_med, p_switch=tot, cum=cum)

def predict(model, p):
    out = {}
    P1, P2 = p["P1"], p["P2"]
    # T23/T24 habituation, low force, 60 stimuli at 1/min, one-phase decay fit as in Rajan 2026
    DT, KF, KB, idx, _ = run_drive(model, p, pulses(0, 60, 1.0, 1.0), 60.0, u_test=1.0)
    pc = p_contract(master(DT, KF, KB), idx, P1, P2)
    out["hab_curve"] = pc
    out["T23_hab_half"], out["T24_hab_plateau"] = one_phase_decay_fit(np.arange(60.0), pc)
    # T31/T32 recovery after 2 h training; probe taps at 2,5,10,20,30,40 min (also stimuli)
    pr_t = [2, 5, 10, 20, 30, 40]
    stim = pulses(0, 120, 1.0, 1.0) + [(119.0 + s, 1.0) for s in pr_t]
    DT, KF, KB, idx, _ = run_drive(model, p, stim, 119.0 + 41, u_test=1.0)
    pc = p_contract(master(DT, KF, KB), idx, P1, P2)
    yy = np.concatenate([[pc[119]], pc[120:]]); tt = np.array([0.0] + pr_t)
    out["rec_curve"] = (tt, yy)
    out["T31_rec_half"], out["T32_rec_plateau"] = one_phase_assoc_fit(tt, yy)
    # T07 15-min pause after 30 high-force stimuli: P(R at probe | H at last stimulus)
    stim = pulses(0, 30, 1.0, U_H) + [(29.0 + 15.0, U_H)]
    DT, KF, KB, idx, _ = run_drive(model, p, stim, 45.0, u_test=U_H)
    j0, j1 = idx[29], idx[30]
    pR = master(DT[j0:j1], KF[j0:j1], KB[j0:j1], pR0=0.0)
    out["T07_frac_recovered_15min"] = pR[-1]
    # T06 per-minute H->R probability during steady 1/min high-force training (interval 59-60)
    DT, KF, KB, idx, _ = run_drive(model, p, pulses(0, 61, 1.0, U_H), 61.0, u_test=U_H)
    sl = slice(idx[59], idx[60])
    out["T06_p21_train"] = 1 - np.exp(-(KB[sl] * DT[sl]).sum())
    fH = fpt_stats(DT, KF, KB, idx, 1.0, 60)
    # low force first passage
    DT, KF, KB, idx, _ = run_drive(model, p, pulses(0, 121, 1.0, 1.0), 121.0, u_test=1.0)
    fL = fpt_stats(DT, KF, KB, idx, 1.0, 120)
    out["T09_p12_low_over_high"] = fH["t_med"] / fL["t_med"]   # ratio of effective switching rates (median first passage)
    # T02 dwell CV at high force (first 30 stimuli) vs geometric with the same mean
    DT, KF, KB, idx, _ = run_drive(model, p, pulses(0, 31, 1.0, U_H), 31.0, u_test=U_H)
    f30 = fpt_stats(DT, KF, KB, idx, 1.0, 30)
    m = f30["mean"]; out["T02_dwell_cv"] = f30["cv"]; out["T02_geom_cv"] = np.sqrt(max(1 - 1 / m, 0))
    out["dwell_mean_high"] = m
    # very high force (stepper), 1/min, 60 stimuli
    uv = p["u_VH"]
    DT, KF, KB, idx, _ = run_drive(model, p, pulses(0, 121, 1.0, uv), 121.0, u_test=uv)
    fV = fpt_stats(DT, KF, KB, idx, 1.0, 120)
    out["T10_vh_slowdown"] = fV["t_med"] / fH["t_med"] if np.isfinite(fH["t_med"]) else np.nan
    out["T12_vh_dwell_cv"] = fV["cv"]
    # ISI 1.2 s at the stepper force
    isi = 1.2 / 60
    n = int(10 / isi)
    DT, KF, KB, idx, _ = run_drive(model, p, pulses(0, n, isi, uv), n * isi, u_test=uv, dt_max=isi)
    fF = fpt_stats(DT, KF, KB, idx, isi, n)
    k25 = int(round(2.5 / isi))
    out["T13_fracH_2p5min"] = fF["cum"][min(k25, len(fF["cum"])) - 1]
    t_med_fast = fF["t_med"]
    out["T14_time_ratio"] = fV["t_med"] / t_med_fast
    out["T15_stim_ratio"] = (t_med_fast / isi) / (fV["t_med"] / 1.0)
    # T40 savings ratio: time to reach 90% of round-1 decrement, round 2 (after 6 h) / round 1
    stim = pulses(0, 60, 1.0, 1.0) + pulses(59.0 + 360.0, 60, 1.0, 1.0)
    DT, KF, KB, idx, _ = run_drive(model, p, stim, 59.0 + 360.0 + 61, u_test=1.0)
    pc = p_contract(master(DT, KF, KB), idx, P1, P2)
    out["T40_savings_ratio"] = savings_ratio(pc[:60], pc[60:])
    return out

def trials_to(curve, level):
    k = np.where(curve <= level)[0]
    if len(k) == 0: return np.nan
    k = k[0]
    if k == 0: return 0.0
    return k - 1 + (curve[k - 1] - level) / (curve[k - 1] - curve[k])

def savings_ratio(c1, c2, frac=0.9):
    lvl = c1[0] - frac * (c1[0] - c1.min())
    a, b = trials_to(c1, lvl), trials_to(c2, lvl)
    return b / a if a and a > 0 else np.nan

# targets: (key, value, sigma, kind) ; kind 'eq' gaussian, 'log' gaussian on log10,
# 'ge' hinge lower bound, 'geom' compare to model geometric CV
TARGETS = [
    ("T23_hab_half", 6.047, 0.9, "eq"),        # sigma = 15% (not stated)
    ("T24_hab_plateau", 0.2051, 0.05, "eq"),   # sigma assigned
    ("T31_rec_half", 6.029, 0.9, "eq"),        # 15%
    ("T32_rec_plateau", 0.81, 0.05, "eq"),
    ("T07_frac_recovered_15min", 0.90, 0.061, "eq"),  # Bernoulli SE, n=24
    ("T06_p21_train", 0.001, 0.5, "log"),      # 'order of' -> 0.5 decade
    ("T09_p12_low_over_high", 2.0, 0.5, "eq"),
    ("T10_vh_slowdown", 4.5, 0.75, "eq"),      # 3-6 as +-2 sigma
    ("T12_vh_dwell_cv", 1 / np.sqrt(5), 0.1, "eq"),   # Erlang k=5
    ("T02_dwell_cv", None, 0.15, "geom"),      # geometric with model mean
    ("T13_fracH_2p5min", 0.9, 0.05, "ge"),
    ("T14_time_ratio", 10.0, 0.1, "gelog"),    # >= 10 (log10 hinge, 0.1 decade)
    ("T15_stim_ratio", 1.0, 0.1, "gelog"),     # > 1
    ("T40_savings_ratio", 40 / 45, 0.05, "eq"),
]

import os
EXCLUDE = set(filter(None, os.environ.get("SM_EXCLUDE", "").split(",")))

def residuals(out):
    r = {}
    for key, v, s, kind in TARGETS:
        if key in EXCLUDE: continue
        x = out.get(key, np.nan)
        if x is None or not np.isfinite(x): r[key] = 10.0; continue
        if kind == "eq": r[key] = (x - v) / s
        elif kind == "log": r[key] = (np.log10(max(x, 1e-12)) - np.log10(v)) / s
        elif kind == "ge": r[key] = min(0.0, x - v) / s
        elif kind == "gelog": r[key] = min(0.0, np.log10(max(x, 1e-12)) - np.log10(v)) / s
        elif kind == "geom": r[key] = (x - out["T02_geom_cv"]) / s
    return r

# (name, low, high, log-scale)
BOUNDS_SHARED = [("P1", 0.5, 1.0, False), ("P2", 0.0, 0.5, False), ("kf", 0.01, 10, True),
                 ("kb", 0.01, 10, True), ("K0", 0.01, 1.0, True), ("gamma", 0.0, 6.0, False),
                 ("u_VH", 1.4, 12.0, False), ("h", 1.0, 40.0, False)]
BOUNDS = {"A": BOUNDS_SHARED + [("w", 1e-4, 5.0, True), ("c", 0.01, 1.0, True), ("tau_g", 0.3, 120, True)],
          "A2": BOUNDS_SHARED + [("w", 1e-4, 5.0, True), ("c", 0.001, 1.0, True),
                                 ("tau_g1", 0.3, 120, True), ("tau_g2", 5, 1e4, True)],
          "D": BOUNDS_SHARED + [("a1", 0.01, 5.0, True), ("a2", 1e-4, 1.0, True),
                                ("tau1", 0.3, 120, True), ("tau2", 5, 1e4, True)]}

def theta_to_p(theta, model):
    p = {}
    for x, (n, lo, hi, lg) in zip(theta, BOUNDS[model]):
        v = 10 ** x if lg else x
        p[n] = float(np.clip(v, lo, hi))
    return p

def de_bounds(model):
    return [(np.log10(lo), np.log10(hi)) if lg else (lo, hi) for n, lo, hi, lg in BOUNDS[model]]

def chi2(p, model):
    try:
        with np.errstate(all="ignore"):
            r = residuals(predict(model, p))
        return float(sum(v * v for v in r.values()))
    except Exception:
        return 1e6

def objective(theta, model):
    return chi2(theta_to_p(theta, model), model)

# ================================================================ divergence predictions
def savings_vs_delay(model, p, delays_min, n_train=60, u=1.0):
    """Round-2/round-1 trials-to-criterion ratio and the first-retest response
    (relative to the naive first response) after a rest of each delay."""
    sav, first = [], []
    for D in delays_min:
        stim = pulses(0, n_train, 1.0, u) + pulses(n_train - 1 + D, n_train, 1.0, u)
        DT, KF, KB, idx, _ = run_drive(model, p, stim, n_train - 1 + D + n_train + 1, u_test=u)
        pc = p_contract(master(DT, KF, KB), idx, p["P1"], p["P2"])
        r = savings_ratio(pc[:n_train], pc[n_train:])
        sav.append(1 - r); first.append(pc[n_train] / pc[0])
    return np.array(sav), np.array(first)

def key_reinstatement(model, p, n_train=120, rest=24 * 60, n_key=10, u_key=0.3, n_probe=10, trained=True, key=True):
    """Train (optional), rest, deliver weak key pulses (u_key < u_write: writes no
    store in A), then probe at the training force. Returns probe responses."""
    stim = pulses(0, n_train, 1.0, 1.0) if trained else []
    t0 = (n_train - 1 + rest) if trained else rest
    if key: stim += pulses(t0, n_key, 1.0, u_key); t1 = t0 + n_key
    else: t1 = t0
    stim += pulses(t1, n_probe, 1.0, 1.0)
    DT, KF, KB, idx, _ = run_drive(model, p, stim, t1 + n_probe + 1, u_test=1.0)
    pc = p_contract(master(DT, KF, KB), idx, p["P1"], p["P2"])
    return pc[-n_probe:]

def savings_with_division(model, p, t_div, times_min, share=0.5, n_train=60):
    """Savings at retest times when the cell divides every t_div minutes during
    the rest (stored variables multiplied by `share` at each division)."""
    out = []
    for D in times_min:
        ev = [(n_train - 1 + k * t_div, share) for k in range(1, int(D // t_div) + 1) if k * t_div < D]
        stim = pulses(0, n_train, 1.0, 1.0) + pulses(n_train - 1 + D, n_train, 1.0, 1.0)
        DT, KF, KB, idx, _ = run_drive(model, p, stim, n_train - 1 + D + n_train + 1, u_test=1.0, events=ev)
        pc = p_contract(master(DT, KF, KB), idx, p["P1"], p["P2"])
        out.append(1 - savings_ratio(pc[:n_train], pc[n_train:]))
    return np.array(out)

# ================================================================ single-cell validations
from scipy.stats import fisher_exact

def step_test(x):
    """Rajan 2023 step detector: minimum Fisher p over all split points."""
    n = len(x); best, bk = 1.0, None
    for k in range(1, n):
        a, b = x[:k], x[k:]
        pv = fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
        if pv < best: best, bk = pv, k
    return best, bk

def edge_dwell(x, thr=0.01):
    """Rajan 2023 edge detector: first split where Fisher p < thr (0 if none)."""
    for k in range(1, len(x)):
        a, b = x[:k], x[k:]
        if fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1] < thr:
            return k
    return 0

def division_regression(model, p, rng, n_cells=200, n_stim=750, u=1.0, share=0.5, tdiv=(20, 120)):
    """Rajan 2026 Fig 6D protocol: training at 1/min; each cell divides at a random
    time; contraction frequency over 20 stimuli before vs (one progeny) 20 after."""
    par, prog = [], []
    for i in range(n_cells):
        td = rng.uniform(*tdiv)
        DT, KF, KB, idx, _ = run_drive(model, p, pulses(0, int(td) + 21, 1.0, u), int(td) + 21.0,
                                       u_test=u, events=[(td, share)])
        st, c, _ = simulate_cells(DT, KF, KB, idx, p["P1"], p["P2"], 1, rng)
        k = int(np.ceil(td))
        par.append(c[0, k - 20:k].mean()); prog.append(c[0, k:k + 20].mean())
    par, prog = np.array(par), np.array(prog)
    A = np.vstack([par, np.ones_like(par)]).T
    (slope, icpt), *_ = np.linalg.lstsq(A, prog, rcond=None)
    r2 = np.corrcoef(par, prog)[0, 1] ** 2
    return slope, icpt, r2, par, prog
