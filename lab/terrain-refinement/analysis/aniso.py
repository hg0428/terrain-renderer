import numpy as np, json
from measure_lib import *
from proto_lib import *
T=np.load('truth2m.npy').astype(np.float64)
def along_across(R,U,s_mask):
    _,gx,gy=slope_deg(U,2.0); g=np.hypot(gx,gy); ux,uy=gx/np.maximum(g,1e-9),gy/np.maximum(g,1e-9)
    ry,rx=np.gradient(R,2.0); a=(rx*ux+ry*uy); c=(-rx*uy+ry*ux)
    return float(a[s_mask].std()),float(c[s_mask].std())
res={}
for k in (4,16):
    c=block(T,k); U=catmull_up(c,k); Tc=T[:U.shape[0],:U.shape[1]]; m=8*k
    sl=(slice(m,-m),slice(U.shape[1]//2,-m)); su,_,_=slope_deg(U,2.0)
    o={}
    for a_,b_ in ((5,20),(20,35),(35,50),(50,90)):
        msk=(su[sl]>=a_)&(su[sl]<b_); al,ac=along_across((Tc-U)[sl],U[sl],msk); o[f'{a_}-{b_}']=round(al/ac,3)
    res[f'{2*k}m truth along/across']=o
    for stretch in (1.0,1.5,2.0,3.0):
        F=refine(U,c,k,stretch=stretch)
        st,_,_=slope_deg(Tc[sl],2.0); sf,_,_=slope_deg(F[sl],2.0)
        o2={f'>{th}':[round(float((st>th).mean()),4),round(float((sf>th).mean()),4)] for th in (30,45,60,70,80)}
        o3={}
        for a_,b_ in ((5,20),(20,35),(35,50),(50,90)):
            msk=(su[sl]>=a_)&(su[sl]<b_); al,ac=along_across((F-U)[sl],U[sl],msk); o3[f'{a_}-{b_}']=round(al/ac,3)
        res[f'{2*k}m stretch {stretch}']={'slope truth/refined':o2,'along/across':o3}
print(json.dumps(res,indent=1)); json.dump(res,open('aniso.json','w'),indent=1)
