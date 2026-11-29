"""
Eckert et al. (2024) habituation models: summary statistics reported in Section 2.2 and
electronic supplementary material, Document S1.

Inputs (all in ../data/eckert/):
  eckert_sweep.json  - output of eckert_sweep.py 200  (published, 28 one-at-a-time edge sets and
                       200 joint log-uniform samples per model; RNG seed 11)
  eckert_mu1.json    - output of eckert_mu1.py (same parameter sets; rests of 1, 3, 10, 30 / mu_1)
  sensitivity_*_concat/sensitivity_*.txt - Eckert et al. validated log10 ranges (C++ parameter order)
  ../results/logs/ciff.log, cnf.log - stdout of `python eckert_run.py CIFF` / `CNF`

Outputs (../results/): eckert_sweep_mu1.csv, decay_rate_check.csv, eckert_summary.txt
Run from code/:  python eckert_summary.py
"""
import os, json, ast, importlib.util, warnings
import numpy as np, pandas as pd
from scipy.optimize import approx_fprime
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
os.makedirs("../results", exist_ok=True)
LOG = []
def report(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)

def load_json(path):
    if os.path.exists(path): return json.load(open(path))
    return [json.loads(l) for l in open(path[:-5] + ".jsonl")]   # JSON Lines copy

spec = importlib.util.spec_from_file_location("es", "eckert_sweep.py")
es = importlib.util.module_from_spec(spec); spec.loader.exec_module(es)

# ---------------- 1. Sensitivity sweep (eckert_sweep.json): counts and maxima ----------------
R = pd.DataFrame(load_json("../data/eckert/eckert_sweep.json"))
R["kind"] = R.tag.str.split("_").str[0]
report("Parameter sets per model and kind:"); report(R.groupby(["model", "kind"]).size().to_string())
ok = R[(R.habituates == True) & R.rt.notna()].copy()
report("\nHabituating and recovering sets:"); report(ok.groupby(["model", "kind"]).size().to_string())
report("Non-habituating:", R[R.habituates == False].groupby(["model", "kind"]).size().to_dict())

# ---------------- 2. Overshoot statistics (Section 2.2: 86.5% and 0.12/mu_1) ----------------
# Regenerate the jointly sampled parameter vectors in the same RNG order as eckert_sweep.py.
rng = np.random.default_rng(11); Pv = {}
for name, b in es.BASE.items():
    sens = np.loadtxt(b["sens"]); p0 = np.array(b["p"])
    for i in range(200):
        p = p0.copy()
        for c in range(14): p[es.CPP2P[c]] *= 10 ** rng.uniform(sens[c, 1], sens[c, 0])
        Pv[(name, f"joint_{i}")] = p
def mu1(name, p):
    J = np.array([approx_fprime(np.zeros(6), lambda x, i=i: es.F[name](x, 0, *p)[i], 1e-9) for i in range(6)])
    ev = np.linalg.eigvals(J).real; return -max(e for e in ev if e < -1e-12)
hi = ok[(ok.model == "CIFF") & (ok.kind == "joint")].copy()
hi["mu1_rt"] = [mu1("CIFF", Pv[("CIFF", t)]) * rt for t, rt in zip(hi.tag, hi.rt)]
n_over = int((hi.rec_3 > 1.05).sum())
report("\nCIFF joint habituating sets: %d" % len(hi))
report("Overshoot after rest (probe/naive > 1.05 at 3 recovery times): %d/%d = %.1f%%" % (n_over, len(hi), 100 * n_over / len(hi)))
report("Median time to cross 95%% recovery, in units of 1/mu_1: %.2f" % hi.mu1_rt.median())

# ---------------- 3. Savings at multiples of 1/mu_1 (eckert_mu1.json -> eckert_sweep_mu1.csv) ----------------
M = pd.DataFrame(load_json("../data/eckert/eckert_mu1.json")); M["kind"] = M.tag.str.split("_").str[0]
for k in [1, 3, 10, 30]:
    M[f"abs_sav_{k}"] = M[f"sav_{k}"].abs(); M[f"abs_key_{k}"] = M[f"key_{k}"].abs(); M[f"dev_rec_{k}"] = (M[f"rec_{k}"] - 1).abs()
report("\nSets in eckert_mu1.json:"); report(M.groupby(["model", "kind"]).size().to_string())
for k in [1, 3, 10, 30]:
    report(k, "max |sav|*e^k =", f"{(M[f'abs_sav_{k}'] * np.exp(k)).max():.2f}")
M.to_csv("../results/eckert_sweep_mu1.csv", index=False)

# ---------------- 4. Savings decay rate vs slowest rest eigenvalue (published parameters) ----------------
f_ff, f_fb = es.f_ff, es.f_fb
F = {"CIFF": f_ff, "CNF": f_fb}
MODELS = {
    'CIFF': dict(f=f_ff, p=[0.023, 34.44, 17.7071, 0.038241, 57.9236, 1.39117, 0.000534, 0.016011, 14.3342, 4.33609, 0.001471, 26.1702, 45.9986, 0.79082], T=15, S=10),
    'CNF': dict(f=f_fb, p=[0.230081, 33.9724, 0.0490086, 0.0211482, 7.74146, 18.194, 0.000690869, 0.0373467, 15.9387, 1.0256, 0.000423467, 7.50814, 22.3856, 1.14693], T=10, S=15)
}

def parse(log):
    rows = []
    rt = None
    for line in open(log):
        if line.startswith(('CIFF rt', 'CNF rt')):
            rt = float(line.split()[2])
        if line.strip().startswith('k ['):
            rows.append(ast.literal_eval(line.split('k ', 1)[1].rsplit(']', 1)[0] + ']'))
    return rt, np.array(rows)

check = []
LOGS = [(m_, l_ if (os.path.exists(l_) and os.path.getsize(l_) > 0) else l_.replace('../results/logs', '../data/eckert/logs'))
        for m_, l_ in [('CIFF', '../results/logs/ciff.log'), ('CNF', '../results/logs/cnf.log')]]
for name, log in LOGS:
    rt, rows = parse(log)
    b = MODELS[name]
    J = np.array([approx_fprime(np.zeros(6), lambda x, i=i: F[name](x, 0, *b['p'])[i], 1e-9) for i in range(6)])
    ev = np.linalg.eigvals(J).real
    slow = -max(e for e in ev if e < -1e-9)
    meas = np.log(rows[0, 2] / rows[1, 2]) / ((rows[1, 0] - rows[0, 0]) * rt)
    check.append(dict(model=name, slowest_nonzero_rate=slow, kMi2=b['p'][10], measured_savings_decay=meas, ratio=meas/slow))

C = pd.DataFrame(check)
report('Decay-rate check:'); report(C.to_string(index=False))
C.to_csv("../results/decay_rate_check.csv", index=False)
open("../results/eckert_summary.txt", "w").write("\n".join(LOG) + "\n")
