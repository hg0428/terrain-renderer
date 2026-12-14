import numpy as np, json
from measure_lib import *
def gblur(a,s):
    r=int(3*s); x=np.arange(-r,r+1); g=np.exp(-x*x/(2*s*s)); g/=g.sum()
    a=np.apply_along_axis(lambda v: np.convolve(np.pad(v,r,mode='edge'),g,'valid'),0,a)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v,r,mode='edge'),g,'valid'),1,a)
T=np.load('truth2m.npy').astype(np.float64)
res={}
for k in (4,16):
    c=block(T,k)                       # source samples (coarse grid)
    # roughness on the coarse grid: high-pass at the finest resolved octave (2-4 spacings)
    hp=c-gblur(c,1.0)
    win=4.0                             # window in coarse samples
    rho=np.sqrt(gblur(hp*hp,win))       # metres
    U=catmull_up(c,k); m=8*k
    Tc=T[:U.shape[0],:U.shape[1]]; R=(Tc-U)
    # local residual rms on the coarse grid (block mean of R^2 then same window)
    R2=block(R*R,k); rl=np.sqrt(gblur(R2,win))
    s=c.shape; e=8
    rho,rl=rho[e:-e,e:-e],rl[e:-e,e:-e]
    half=rho.shape[1]//2
    cal=(slice(None),slice(0,half)); val=(slice(None),slice(half,None))
    cfit=float(np.median(rl[cal]/np.maximum(rho[cal],1e-6)))
    lr=lambda a,b: float(np.corrcoef(np.log(a.ravel()+1e-4),np.log(b.ravel()+1e-4))[0,1])
    pred=cfit*rho[val]; ratio=rl[val]/np.maximum(pred,1e-6)
    res[f'{2*k}m']={'c':cfit,'log_corr_val':lr(rho[val],rl[val]),'val_ratio_p10_p50_p90':[round(float(x),3) for x in np.percentile(ratio,[10,50,90])],
                    'rho_p50':float(np.median(rho)),'resid_local_p50':float(np.median(rl))}
print(json.dumps(res,indent=1))
