import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import numpy as np, json, sys, os
from multiprocessing import Pool
from scipy.integrate import solve_ivp
import warnings; warnings.filterwarnings('ignore')
def f_ff(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, I1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, I2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]
def f_fb(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, R1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, R2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]
BASE={'CIFF':dict(f=f_ff,p=[0.023,34.44,17.7071,0.038241,57.9236,1.39117,0.000534,0.016011,14.3342,4.33609,0.001471,26.1702,45.9986,0.79082],T=15,S=10,
                  sens='../data/eckert/sensitivity_feedforward_concat/sensitivity_feedforward.txt'),
      'CNF':dict(f=f_fb,p=[0.230081,33.9724,0.0490086,0.0211482,7.74146,18.194,0.000690869,0.0373467,15.9387,1.0256,0.000423467,7.50814,22.3856,1.14693],T=10,S=15,
                  sens='../data/eckert/sensitivity_feedback_concat/sensitivity_feedback.txt')}
CPP2P=[0,1,2,3,4,5,6,9,10,11,12,13,7,8]   # C++ parameter index -> ODE/notebook index
Ton=1.1111111111111112
F={'CIFF':f_ff,'CNF':f_fb}
def seg(m,X,S,dur,dense=False):
    sol=solve_ivp(lambda t,x:F[m['name']](x,S,*m['p']),(0,dur),X,method='Radau' if S==0 else 'LSODA',rtol=1e-6,atol=1e-10,
                  t_eval=np.linspace(0,dur,40) if dense else None)
    return np.clip(sol.y[:,-1],0,1),(sol.y[5].max() if dense else None)
def pulse(m,X,S=None):
    S=m['S'] if S is None else S
    X,a=seg(m,X,S,Ton,True); X,b=seg(m,X,0,m['T']-Ton,True); return X,max(a,b)
def train(m,X,n):
    pk=[]
    for _ in range(n): X,p=pulse(m,X); pk.append(p)
    return X,np.array(pk)
def rest(m,X,g):
    left=g
    while left>0:
        d=min(left,1e4); X,_=seg(m,X,0,d); left-=d
    return X
def evaluate(job):
    name,p,tag=job
    m=dict(name=name,p=list(p),T=BASE[name]['T'],S=BASE[name]['S'])
    try:
        Xh,pk=train(m,np.zeros(6),200)
        hab = pk[-1]/pk.max()
        if not (hab<0.5): return dict(tag=tag,model=name,habituates=False,hab_ratio=float(hab))
        gs=np.logspace(0,6,49); rt=np.nan
        for g in gs:
            _,p1=pulse(m,rest(m,Xh,g))
            if p1/pk[0]>=0.95: rt=float(g); break
        if np.isnan(rt): return dict(tag=tag,model=name,habituates=True,hab_ratio=float(hab),rt=None)
        rinf=pk[-1]; out=dict(tag=tag,model=name,habituates=True,hab_ratio=float(hab),rt=rt)
        for k in [3,10,100]:
            _,pk2=train(m,rest(m,Xh,k*rt),12)
            out[f'rec_{k}']=float(pk2[0]/pk[0]); out[f'sav_{k}']=float(1-np.sum(pk2[:10]-rinf)/np.sum(pk[:10]-rinf))
        for k in [10]:
            for frac in [0.1,0.02]:
                v=[]
                for Xs in [rest(m,Xh,k*rt),np.zeros(6)]:
                    X=Xs.copy()
                    for _ in range(3): X,_=pulse(m,X,S=frac*m['S'])
                    _,pp=pulse(m,X); v.append(pp)
                out[f'key_{k}_{frac}']=float(1-v[0]/v[1])
        return out
    except Exception as e:
        return dict(tag=tag,model=name,error=str(e)[:100])
if __name__=='__main__':
    rng=np.random.default_rng(11); jobs=[]
    for name,b in BASE.items():
        sens=np.loadtxt(b['sens'])        # rows in C++ order: [log10 up, log10 down]
        p0=np.array(b['p'])
        jobs.append((name,p0,'published'))
        for c in range(14):
            for col,lab in [(0,'up'),(1,'down')]:
                p=p0.copy(); p[CPP2P[c]]*=10**sens[c,col]*(0.999 if col==0 else 1.001)  # just inside validated edge
                jobs.append((name,p,f'OAT_c{c}_{lab}'))
        for i in range(int(sys.argv[1])):
            p=p0.copy()
            for c in range(14): p[CPP2P[c]]*=10**rng.uniform(sens[c,1],sens[c,0])
            jobs.append((name,p,f'joint_{i}'))
    with Pool(12) as pool:
        res=[]
        for r in pool.imap_unordered(evaluate,jobs):
            res.append(r)
            if len(res)%25==0: print(len(res),'/',len(jobs),flush=True)
    json.dump(res,open('../results/eckert_sweep.json','w')); print('done',len(res))
