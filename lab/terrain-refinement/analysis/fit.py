import numpy as np, json
from measure_lib import *
T=np.load('truth2m.npy').astype(np.float64)
out={}
for k in (4,16):
    c=block(T,k); U=catmull_up(c,k); m=8*k
    Tc=T[:U.shape[0],:U.shape[1]][m:-m,m:-m]; U=U[m:-m,m:-m]; R=Tc-U
    H,W=U.shape; half=W//2
    L=lap(U,k)             # laplacian at source step, in metres (sum of 4 neighbours - 4 centre)/4
    s,_,_=slope_deg(U,2.0)
    # fit R = a*L per slope class on calibration half (west)
    cal=np.zeros_like(U,bool); cal[:,:half]=True; val=~cal
    X=L
    a=float((X[cal]*R[cal]).sum()/(X[cal]**2).sum())
    Rd=R-a*X
    o={'spacing_m':2*k,'sharpen_a':a,
       'rmse_interp_val':float(R[val].std()),'rmse_sharpened_val':float(Rd[val].std()),
       'band_rms_val_before':band_rms(R[:, half:]),'band_rms_val_after':band_rms(Rd[:, half:])}
    bins=[0,10,20,30,40,50,60,90]
    o['stoch_rms_over_spacing_by_slope']={f'{a_}-{b_}':round(float(Rd[val&(s>=a_)&(s<b_)].std()/(2*k)),4) for a_,b_ in zip(bins,bins[1:])}
    out[f'{2*k}m']=o
print(json.dumps(out,indent=1)); json.dump(out,open('fit.json','w'),indent=1)
