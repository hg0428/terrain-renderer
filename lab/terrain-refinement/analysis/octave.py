import numpy as np, json
from measure_lib import *
from proto_lib import gblur
T=np.load('truth2m.npy').astype(np.float64)
k=4; c=block(T,k); U=catmull_up(c,k); Tc=T[:U.shape[0],:U.shape[1]]; R=Tc-U; m=8*k
# residual bands by difference of gaussians (sigma in 2 m px): ~4-8 m, 8-16 m, 16-32 m
b1=gblur(R,0.6)-gblur(R,1.2); b2=gblur(R,1.2)-gblur(R,2.4); b3=gblur(R,2.4)-gblur(R,4.8)
# source octave ratio on the coarse grid
h1=c-gblur(c,1.0); h2=gblur(c,1.0)-gblur(c,2.0)
w=4.0; r_src=np.sqrt(gblur(h2*h2,w))/np.maximum(np.sqrt(gblur(h1*h1,w)),1e-6); R_src=catmull_up(r_src,k)
su,_,_=slope_deg(U,2.0); sl=(slice(m,-m),slice(U.shape[1]//2,-m))
out={}
for a_,b_ in ((5,20),(20,35),(35,50),(50,90)):
    msk=(su[sl]>=a_)&(su[sl]<b_)
    e=[float(np.sqrt((b[sl][msk]**2).mean())) for b in (b1,b2,b3)]
    out[f'{a_}-{b_}']={'resid 4-8:8-16:16-32 m':[round(x,3) for x in e],'ratio fine/mid':round(e[0]/e[1],3),'src octave ratio p50':round(float(np.median(R_src[sl][msk])),3)}
print(json.dumps(out,indent=1))
