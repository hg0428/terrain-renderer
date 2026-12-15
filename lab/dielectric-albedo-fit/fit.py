import numpy as np,pickle
from albedo import *
d=np.array(pickle.load(open('ceff.pkl','rb')))
eta,a,nv,ce,e,e1=d.T
e1fit=np.array([sum(fitab(x,y)) for x,y in zip(nv,a)])
print('E1 fit rel err worst %.4f mean %.4f'%(np.abs(e1fit/e1-1).max(),np.abs(e1fit/e1-1).mean()))
wt=np.where(eta<1.2,0.3,1.0)
K,J=3,3
s=np.sqrt(a); X=np.stack([s**k*nv**j for k in range(1,K+1) for j in range(J+1)],-1)
coef,*_=np.linalg.lstsq(X,ce-nv,rcond=None)
def res(c):
    pred=np.clip(nv+X@c,1e-3,1.0); return wt*(fres(pred,eta)*e1fit/e-1)
lam=1e-2;r=res(coef)
for it in range(200):
    Jm=np.stack([(res(coef+1e-5*np.eye(12)[i])-r)/1e-5 for i in range(12)],-1)
    step=np.linalg.solve(Jm.T@Jm+lam*np.eye(12),-Jm.T@r); r2=res(coef+step)
    if (r2**2).sum()<(r**2).sum(): coef=coef+step;r=r2;lam*=0.5
    else: lam*=4
err=r/wt
for lo in [1.1,1.33]:
    m=eta>=lo; print('eta>=',lo,'worst %.3f mean %.4f abs worst %.4f'%(np.abs(err[m]).max(),np.abs(err[m]).mean(),np.abs(err[m]*e[m]).max()))
m=(eta>=1.33)&(nv>=0.2); print('eta>=1.33 nv>=0.2 worst %.3f mean %.4f'%(np.abs(err[m]).max(),np.abs(err[m]).mean()))
print([float('%.5g'%c) for c in coef])
pickle.dump(coef,open('coef.pkl','wb'))
