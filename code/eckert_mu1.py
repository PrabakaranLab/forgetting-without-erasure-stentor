import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import numpy as np, json, importlib.util, warnings; warnings.filterwarnings('ignore')
from multiprocessing import Pool
from scipy.optimize import approx_fprime
spec=importlib.util.spec_from_file_location('es','eckert_sweep.py'); es=importlib.util.module_from_spec(spec); spec.loader.exec_module(es)
def mu1(name,p):
    J=np.array([approx_fprime(np.zeros(6),lambda x,i=i: es.F[name](x,0,*p)[i],1e-9) for i in range(6)])
    ev=np.linalg.eigvals(J).real; return -max(e for e in ev if e<-1e-12)
def run(job):
    name,p,tag=job; m=dict(name=name,p=list(p),T=es.BASE[name]['T'],S=es.BASE[name]['S'])
    Xh,pk=es.train(m,np.zeros(6),200)
    if not pk[-1]/pk.max()<0.5: return None
    mu=mu1(name,p); rinf=pk[-1]; out=dict(model=name,tag=tag,mu1=mu)
    for k in [1,3,10,30]:
        Xr=es.rest(m,Xh,k/mu); _,pk2=es.train(m,Xr,12)
        out[f'rec_{k}']=float(pk2[0]/pk[0]); out[f'sav_{k}']=float(1-np.sum(pk2[:10]-rinf)/np.sum(pk[:10]-rinf))
        v=[]
        for Xs in [es.rest(m,Xh,k/mu),np.zeros(6)]:
            X=Xs.copy()
            for _ in range(3): X,_=es.pulse(m,X,S=0.1*m['S'])
            _,pp=es.pulse(m,X); v.append(pp)
        out[f'key_{k}']=float(1-v[0]/v[1])
    return out
if __name__=='__main__':
    rng=np.random.default_rng(11); jobs=[]
    for name,b in es.BASE.items():
        sens=np.loadtxt(b['sens']); p0=np.array(b['p']); jobs.append((name,p0,'published'))
        for c in range(14):
            for col,lab in [(0,'up'),(1,'down')]:
                p=p0.copy(); p[es.CPP2P[c]]*=10**sens[c,col]*(0.999 if col==0 else 1.001); jobs.append((name,p,f'OAT_c{c}_{lab}'))
        for i in range(200):
            p=p0.copy()
            for c in range(14): p[es.CPP2P[c]]*=10**rng.uniform(sens[c,1],sens[c,0])
            jobs.append((name,p,f'joint_{i}'))
    with Pool(12) as pool: res=[r for r in pool.map(run,jobs) if r]
    json.dump(res,open('../results/eckert_mu1.json','w')); print('done',len(res))
