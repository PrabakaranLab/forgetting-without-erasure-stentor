import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import sys, json, numpy as np
sys.path.insert(0, '.')
import stochastic_models as sm
from scipy.optimize import differential_evolution, minimize
model = sys.argv[1]; seed = int(sys.argv[2])
if __name__ == '__main__':
    import multiprocessing as mp
    pool = mp.get_context('fork').Pool(7)
    res = differential_evolution(sm.objective, sm.de_bounds(model), args=(model,), seed=seed,
                                 popsize=20, maxiter=400, tol=1e-7, polish=False, workers=pool.map,
                                 updating='deferred', init='sobol')
    loc = minimize(sm.objective, res.x, args=(model,), method='Nelder-Mead',
                   options=dict(maxiter=6000, xatol=1e-5, fatol=1e-6))
    best = loc if loc.fun < res.fun else res
    json.dump(dict(model=model, seed=seed, chi2=float(best.fun), theta=list(map(float, best.x)),
                   de_chi2=float(res.fun)), open(f'../results/fit_{model}_{seed}.json', 'w'))
    print(model, seed, res.fun, loc.fun)
