import numpy as np, json
from measure_lib import *
from proto_lib import *
T=np.load('truth2m.npy').astype(np.float64)
res={}
for k in (4,16):
    c=block(T,k); U=catmull_up(c,k); Tc=T[:U.shape[0],:U.shape[1]]; m=8*k
    cal=(slice(m,-m),slice(m,U.shape[1]//2)); val=(slice(m,-m),slice(U.shape[1]//2,-m))
    for sigma in (0.0,0.8,1.2,1.6):
      for corr in (0.5,1.0):
        if sigma==0 and corr==1.0: continue
        F=refine_int(U,c,k,sigma,corr)
        row={}
        for nm,sl in (('cal',cal),('val',val)):
            st,_,_=slope_deg(Tc[sl],2.0); sf,_,_=slope_deg(F[sl],2.0)
            row[nm]={f'>{th}':[round(float((st>th).mean()),4),round(float((sf>th).mean()),4)] for th in (45,60,70,80)}
        res[f'{2*k}m sigma {sigma} corr {corr}']=row
        print(f'{2*k}m s{sigma} c{corr}',json.dumps(row['val']),flush=True)
json.dump(res,open('inter.json','w'),indent=1)
