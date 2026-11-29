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
import numpy as np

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
