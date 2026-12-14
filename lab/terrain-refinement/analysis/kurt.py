import numpy as np, json
from measure_lib import *
from proto_lib import *
T=np.load('truth2m.npy').astype(np.float64)
def kurt(x): x=x-x.mean(); return float((x**4).mean()/(x**2).mean()**2)
res={}
for k in (4,16):
    c=block(T,k); U=catmull_up(c,k); Tc=T[:U.shape[0],:U.shape[1]]; m=8*k
    sl=(slice(m,-m),slice(U.shape[1]//2,-m)); su,_,_=slope_deg(U,2.0)
    F=refine(U,c,k)
    for name,R in (('truth',Tc-U),('gauss',F-U)):
        ry,rx=np.gradient(R[sl],2.0); h=R[sl]
        o={}
        for a_,b_ in ((5,20),(20,35),(35,50),(50,90)):
            msk=(su[sl]>=a_)&(su[sl]<b_)
            o[f'{a_}-{b_}']={'grad_rms':round(float(np.sqrt((rx[msk]**2+ry[msk]**2).mean())),3),'grad_kurt':round(kurt(rx[msk]),2),'h_kurt':round(kurt(h[msk]),2)}
        res[f'{2*k}m {name}']=o
print(json.dumps(res,indent=1))
