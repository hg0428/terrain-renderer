import numpy as np,pickle
r=pickle.load(open('e1.pkl','rb')); x,y,t=r.T
# variables: x = nv, u = sqrt(alpha) to resolve the mirror end
u=np.sqrt(y)
def terms(x,u):
    return np.stack([np.ones_like(x),x,u,x*u,x*x,u*u,x*x*u,x*u*u,x*x*u*u],-1)
T=terms(x,u)
def model(c):
    n=T@c[:9]; d=1+T[:,1:]@c[9:]
    return n/d
# linear start: n - t*d_rest = t
Alin=np.concatenate([T,-(t[:,None]*T[:,1:])],1)
c,*_=np.linalg.lstsq(Alin,t,rcond=None)
def res(c): return model(c)/t-1
lam=1e-3;rr=res(c)
for it in range(400):
    J=np.stack([(res(c+1e-6*np.eye(17)[i])-rr)/1e-6 for i in range(17)],-1)
    st=np.linalg.solve(J.T@J+lam*np.eye(17),-J.T@rr); r2=res(c+st)
    if (r2**2).sum()<(rr**2).sum(): c=c+st;rr=r2;lam*=0.5
    else: lam*=4
print('rel err worst %.4f mean abs %.4f'%(np.abs(rr).max(),np.abs(rr).mean()))
print([float('%.6g'%v) for v in c])
pickle.dump(c,open('e1coef.pkl','wb'))
