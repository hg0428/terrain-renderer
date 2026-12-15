import numpy as np
from albedo import *
def inv(F,eta):
    cs=np.linspace(1e-4,1,40001); fs=fres(cs,eta)
    return np.interp(F,fs[::-1],cs[::-1])
nvs=[1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.05]
als=[0.01,0.04,0.09,0.16,0.25,0.4,0.6,0.8,1.0]
etas=[1.1,1.33,1.5,2.0,2.5]
data=[]
for eta in etas:
    for a in als:
        for nv in nvs:
            e,e1=exact(nv,a,eta,1000)
            data.append((eta,a,nv,inv(e/e1,eta),e,e1))
import pickle; pickle.dump(data,open('ceff.pkl','wb'))
d=np.array(data)
for eta in etas:
    m=d[:,0]==eta
    print(eta,'c_eff alpha .25:',np.round(d[m&(d[:,1]==0.25)][:,3],3))
