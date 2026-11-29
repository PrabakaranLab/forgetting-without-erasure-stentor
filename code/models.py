"""
Layered, append-only memory with keyed access (model A) versus a
two-timescale decaying-memory model (model D, in the class of
negative-feedback / incoherent-feedforward covalent-modification
models studied by Eckert et al. 2024; reimplemented here, NOT their code).

Time unit: minutes. Stimuli are discrete pulses with a frequency band b
and an intensity u in [0, 1]. Between pulses all variables relax
exponentially (exact solution), so long retention intervals cost nothing.
"""
import copy
import numpy as np

# ---------------- shared response read-out ----------------
def p_contract(E, K=0.35, h=4.0):
    """Probability of contraction given expressed memory E (Hill repression)."""
    return 1.0 / (1.0 + (max(E, 0.0) / K) ** h)

# ---------------- model D: decaying memory ----------------
class DecayModel:
    """m1: fast memory written by the stimulus; m2: slow memory written by m1
    (concatenated motif). Both reverse (decay) when stimulation stops."""
    def __init__(self, bands=2, a1=0.12, a2=0.04, tau1=10.0, tau2=24*60.0,
                 w1=0.6, w2=0.6):
        self.m1 = np.zeros(bands); self.m2 = np.zeros(bands)
        self.a1, self.a2, self.tau1, self.tau2 = a1, a2, tau1, tau2
        self.w1, self.w2 = w1, w2
    def relax(self, dt):
        self.m1 *= np.exp(-dt / self.tau1); self.m2 *= np.exp(-dt / self.tau2)
    def expressed(self, b):
        return self.w1 * self.m1[b] + self.w2 * self.m2[b]
    def pulse(self, b, u=1.0):
        p = p_contract(self.expressed(b))
        self.m1[b] += u * self.a1 * (1 - self.m1[b])
        self.m2[b] += u * self.a2 * self.m1[b] * (1 - self.m2[b])
        return p

# ---------------- model A: append-only store + keyed gate ----------------
class AccessModel:
    """S_b: storage layer for band b. Written only by suprathreshold stimuli,
    never decays (no rewriting, no erasure).
    G_b: access gate for band b. Opened by ANY stimulus in band b (including a
    weak 'key' that writes nothing); closes with time constant tau_g.
    Expressed memory E_b = G_b * S_b."""
    def __init__(self, bands=2, w=0.05, c=0.15, tau_g=12.0, u_write=0.5):
        self.S = np.zeros(bands); self.G = np.zeros(bands)
        self.w, self.c, self.tau_g, self.u_write = w, c, tau_g, u_write
    def relax(self, dt):
        self.G *= np.exp(-dt / self.tau_g)          # access closes; S untouched
    def expressed(self, b):
        return 1.2 * self.G[b] * self.S[b]
    def pulse(self, b, u=1.0):
        p = p_contract(self.expressed(b))
        if u >= self.u_write:                        # write (append) only if suprathreshold
            self.S[b] += u * self.w * (1 - self.S[b])
        self.G[b] += self.c * (1 - self.G[b])        # any band-matched input opens access
        return p

# ---------------- protocols ----------------
def train(model, n=60, isi=1.0, b=0, u=1.0):
    out = []
    for i in range(n):
        out.append(model.pulse(b, u)); model.relax(isi)
    return np.array(out)

def pulses_to_criterion(curve, crit=0.5):
    idx = np.where(curve < crit)[0]
    return idx[0] + 1 if len(idx) else len(curve) + 1

def snapshot(m):
    return copy.deepcopy(m.__dict__)

def restore(m, s):
    m.__dict__.clear()
    m.__dict__.update(copy.deepcopy(s))

# ---------------- hierarchy: stochastic access depth ----------------
BEHAV = ["rest", "bend", "cilia reversal", "contraction", "detachment"]

def hierarchy_trial(rng, n_sites=12, theta=(2, 5, 8, 11), kp=0.12, kd=0.02,
                    q=0.0, A0=0, t_max=600.0, min_dwell=2.0):
    """Gillespie simulation (time in SECONDS) of a multisite access protein
    during continuous irritant exposure. A = phosphorylated sites = access depth.
    Distributive phosphorylation adds one site per event; with probability q an
    event is processive and adds a geometric(0.5) burst. Phosphatase removes one
    site per event (rate kd per phosphorylated site). Behaviour = deepest layer
    opened (A >= theta_i). Detachment is absorbing. A behaviour is 'observed'
    only if it lasts >= min_dwell s (video resolution)."""
    A, t = A0, 0.0
    beh = lambda a: int(np.searchsorted(theta, a, side="right"))
    segs = []                                       # (behaviour, start, end)
    cur, start = beh(A), 0.0
    while t < t_max:
        free = n_sites - A
        r_up, r_dn = kp * free, kd * A
        R = r_up + r_dn
        if R == 0: break
        dt = rng.exponential(1 / R); t += dt
        if rng.random() < r_up / R:
            step = 1 + (rng.geometric(0.5) if rng.random() < q else 0)
            A = min(n_sites, A + step)
        else:
            A -= 1
        nb = beh(A)
        if nb != cur:
            segs.append((cur, start, t)); cur, start = nb, t
        if cur == 4:
            segs.append((4, t, t)); break
    observed = [s[0] for s in segs if (s[2] - s[1]) >= min_dwell or s[0] == 4]
    seq = []                                        # collapse repeats
    for x in observed:
        if x != 0 and (not seq or seq[-1] != x): seq.append(x)
    t_detach = t if cur == 4 else np.nan
    return seq, t_detach

def classify(seq):
    if not seq or seq[-1] != 4: return "no detachment"
    if seq == [1, 2, 3, 4]: return "full ordered hierarchy"
    if any(b < a for a, b in zip(seq, seq[1:])): return "order reversal"
    return "skipped step(s)"

# ---------------- model A2: non-saturating append-only store ----------------
class PooledAccessModel:
    """Append-only store drawn from a finite pool of unwritten molecules.
    Each training EPISODE e (a bout in band b) irreversibly converts free
    molecules into its own record layer S_e; written molecules never revert.
    P_free is the unwritten fraction of the pool. Each pulse writes a fixed amount
    until the pool is exhausted, so capacity = pool / (amount per episode).
    Each layer is tagged with the key (band) present when it was written; a
    band-b gate G_b exposes every layer written under key b.
      write per suprathreshold pulse:  dS_e = min(w*u, P_free) ;  P_free -= dS_e
      gate:                            G_b <- G_b + c (1 - G_b),  dG_b/dt = -G_b/tau_g
      expression in band b:            E_b = alpha * G_b * f(sum_{e: key_e=b} S_e)
    with f(x) = x / (x + s_half) (read-out saturation, NOT storage saturation)."""
    def __init__(self, bands=3, w=2e-4, c=0.15, tau_g=12.0, u_write=0.5,
                 alpha=1.2, s_half=0.003):
        self.P_free = 1.0; self.layers = []          # list of [band, S_e]
        self.G = np.zeros(bands); self.cur = None
        self.w, self.c, self.tau_g, self.u_write = w, c, tau_g, u_write
        self.alpha, self.s_half = alpha, s_half
    def new_episode(self, b):
        self.layers.append([b, 0.0]); self.cur = len(self.layers) - 1
    def relax(self, dt):
        self.G *= np.exp(-dt / self.tau_g); self.cur = None if dt > 60 else self.cur
    def stored(self, b):
        return sum(s for bb, s in self.layers if bb == b)
    def expressed(self, b):
        x = self.stored(b); return self.alpha * self.G[b] * x / (x + self.s_half)
    def pulse(self, b, u=1.0):
        p = p_contract(self.expressed(b))
        if u >= self.u_write:
            if self.cur is None or self.layers[self.cur][0] != b: self.new_episode(b)
            d = min(self.w * u, self.P_free)          # fixed write per pulse until pool empty
            self.layers[self.cur][1] += d; self.P_free -= d
        self.G[b] += self.c * (1 - self.G[b])
        return p
