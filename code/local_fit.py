import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import os, sys, json, numpy as np, multiprocessing as mp
sys.path.insert(0, '.')
import stochastic_models as sm
from scipy.optimize import minimize
model = sys.argv[1]
def p_to_theta(p, m): return np.array([np.log10(p[n]) if lg else p[n] for n, lo, hi, lg in sm.BOUNDS[m]])
def run(theta):
    r = minimize(sm.objective, theta, args=(model,), method='Nelder-Mead',
                 options=dict(maxiter=5000, xatol=1e-5, fatol=1e-6, adaptive=True))
    return float(r.fun), list(map(float, r.x))
if __name__ == '__main__':
    starts = []
    for f in [f'fit_{model}_{s}.json' for s in (5,)] + [f'fit_{model}_local.json']:
        try:
            j = json.load(open(f))
            if len(j['theta']) == len(sm.BOUNDS[model]): starts.append(np.array(j['theta']))
        except Exception: pass
    p0 = dict(P1=0.79, P2=0.19, kf=0.9, kb=0.5, K0=0.36, gamma=1.3, u_VH=5, h=16, w=0.3, c=0.3, tau_g=5)
    if model == 'A': starts.append(p_to_theta(p0, 'A'))
    import os.path
    if os.path.exists(f'extra_starts_{model}.json'):
        for q in json.load(open(f'../results/extra_starts_{model}.json')): starts.insert(0, p_to_theta(q, model))
    rng = np.random.default_rng(7); b = np.array(sm.de_bounds(model))
    base = list(starts)
    for k in range(13 - len(base)):
        s = base[k % len(base)] + rng.normal(0, 0.15, len(b)) * (b[:, 1] - b[:, 0])
        starts.append(np.clip(s, b[:, 0], b[:, 1]))
    with mp.get_context('fork').Pool(13) as pool:
        out = pool.map(run, starts)
    out.sort(key=lambda x: x[0])
    json.dump(dict(model=model, chi2=out[0][0], theta=out[0][1], all=[o[0] for o in out]), open(f'../results/fit_{model}_local{os.environ.get("SM_TAG","")}.json', 'w'))
    print(model, [round(o[0], 2) for o in out])
