import numpy as np,pickle
from albedo import *
nvs=np.concatenate([[0.02,0.04,0.06,0.08],np.linspace(0.1,1.0,19)])
als=np.concatenate([[0.001,0.003,0.006],np.linspace(0.01,0.1,6),np.linspace(0.15,1.0,12)])
rows=[]
for a in als:
    for nv in nvs:
        _,e1=exact(nv,a,1.5,1800); rows.append((nv,a,e1))
pickle.dump(np.array(rows),open('e1.pkl','wb'))
r=np.array(rows)
fit=np.array([sum(fitab(x,y)) for x,y,_ in r])
err=fit/r[:,2]-1
print('current fit: worst %.4f mean abs %.4f'%(np.abs(err).max(),np.abs(err).mean()))
i=np.argsort(-np.abs(err))[:6]
for k in i: print(r[k],err[k])
