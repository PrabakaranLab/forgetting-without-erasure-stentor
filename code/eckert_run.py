import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'), exist_ok=True)
import numpy as np, sys, json, time
from scipy.integrate import solve_ivp
def f_ff(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, I1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, I2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]
def f_fb(X,S,kIa1,kIi1,kMa1,kMi1,kRa1,kRi1,K_1,kIa2,kIi2,kMa2,kMi2,kRa2,kRi2,K_2):
    I1,M1,R1,I2,M2,R2=X
    return [S*kIa1*(1-I1)-kIi1*I1, R1*kMa1*(1-M1)-kMi1*M1, I1*kRa1*(1-R1)-M1*kRi1*R1/(K_1+R1),
            R1*kIa2*(1-I2)-kIi2*I2, R2*kMa2*(1-M2)-kMi2*M2, I2*kRa2*(1-R2)-M2*kRi2*R2/(K_2+R2)]
M={'CIFF':dict(f=f_ff,p=[0.023,34.44,17.7071,0.038241,57.9236,1.39117,0.000534,0.016011,14.3342,4.33609,0.001471,26.1702,45.9986,0.79082],T=15,S=10),
   'CNF':dict(f=f_fb,p=[0.230081,33.9724,0.0490086,0.0211482,7.74146,18.194,0.000690869,0.0373467,15.9387,1.0256,0.000423467,7.50814,22.3856,1.14693],T=10,S=15)}
Ton=1.1111111111111112
def seg(m,X,S,dur,dense=False):
    sol=solve_ivp(lambda t,x:m['f'](x,S,*m['p']),(0,dur),X,method='Radau' if S==0 else 'LSODA',rtol=1e-6,atol=1e-10,
                  t_eval=np.linspace(0,dur,40) if dense else None)
    y=np.clip(sol.y[:,-1],0,1); return y,(sol.y[5].max() if dense else None)
def pulse(m,X,S=None):
    S=m['S'] if S is None else S
    X,a=seg(m,X,S,Ton,True); X,b=seg(m,X,0,m['T']-Ton,True); return X,max(a,b)
def train(m,X,n):
    pk=[]
    for _ in range(n): X,p=pulse(m,X); pk.append(p)
    return X,np.array(pk)
def rest(m,X,g):
    # chunked rest to avoid huge single spans
    left=g
    while left>0:
        d=min(left,1e4); X,_=seg(m,X,0,d); left-=d
    return X
name=sys.argv[1]; m=M[name]; t0=time.time()
Xh,pk=train(m,np.zeros(6),200)
gs=np.logspace(0,6,25); pr=[]
for g in gs:
    _,p=pulse(m,rest(m,Xh,g)); pr.append(p/pk[0])
    if pr[-1]>=0.95: break
rt=float(g) if pr[-1]>=0.95 else float('nan')
print(name,'rt',rt,'periods',rt/m['T'],'probe curve',np.round(pr,3).tolist(),flush=True)
rinf=pk[-1]
rows=[]
for k in [1,3,10,30,100]:
    _,pk2=train(m,rest(m,Xh,k*rt),12)
    rows.append([k,float(pk2[0]/pk[0]),float(1-np.sum(pk2[:10]-rinf)/np.sum(pk[:10]-rinf))])
    print(' k',rows[-1],round(time.time()-t0),'s',flush=True)
keys={}
for k in [10,100]:
    for frac in [0.1,0.02]:
        vals=[]
        for Xs in [rest(m,Xh,k*rt),np.zeros(6)]:
            X=Xs.copy()
            for _ in range(3): X,_=pulse(m,X,S=frac*m['S'])
            _,p=pulse(m,X); vals.append(p)
        keys[f'{k}xrt_S{frac}']=float(1-vals[0]/vals[1])
print(' keys',keys,flush=True)
json.dump(dict(model=name,rt=rt,T=m['T'],rows=rows,keys=keys,pk=pk[:30].tolist()),open(f'../results/eckert_{name}.json','w'))
