import numpy as np, json
from measure_lib import *
from rough import gblur
T=np.load('truth2m.npy').astype(np.float64)
rng=np.random.default_rng(7)
def powerlaw_noise(shape,s_px,H):
    # isotropic Gaussian field, amplitude per octave ~ lambda^H, wavelengths <= 4 spacings
    n0,n1=shape; f0=np.fft.fftfreq(n0); f1=np.fft.rfftfreq(n1); fr=np.hypot(*np.meshgrid(f0,f1,indexing='ij'))
    lam=1/np.maximum(fr,1e-9)
    amp=np.where(lam<=4*s_px, lam**(H+1.0), 0.0)   # 2D: band power per octave ~ lam^(2H)
    amp[0,0]=0
    w=rng.standard_normal((n0,n1//2+1))+1j*rng.standard_normal((n0,n1//2+1))
    return np.fft.irfft2(w*amp,s=shape)
def project(D,k):
    return D-catmull_up(block(D,k),k)
out={}
for k in (4,16):
    c=block(T,k); U=catmull_up(c,k); Tc=T[:U.shape[0],:U.shape[1]]
    hp=c-gblur(c,1.0); rho=np.sqrt(gblur(hp*hp,4.0)); RHO=catmull_up(rho,k)
    N=project(powerlaw_noise(U.shape,k,1.0),k); N/=N.std()
    D=project(0.52*RHO*N,k); F=U+D
    m=8*k; sl=(slice(m,-m),slice(U.shape[1]//2,-m))   # validation half
    t,u,f=Tc[sl],U[sl],F[sl]
    st,_,_=slope_deg(t,2.0); su,_,_=slope_deg(u,2.0); sf,_,_=slope_deg(f,2.0)
    o={'slope_frac':{th:{'truth':round(float((st>th).mean()),4),'interp':round(float((su>th).mean()),4),'refined':round(float((sf>th).mean()),4)} for th in (45,60,70,80)},
       'band_true_resid':band_rms(t-u),'band_refiner':band_rms(f-u),
       'agg_err_rms_m':float((block(F,k)-c).std()),'agg_err_interp_rms_m':float((block(U,k)-c).std()),
       'pointwise_rmse':{'interp':float((t-u).std()),'refined':float((t-f).std())}}
    # local amplitude check
    rl=np.sqrt(gblur(block((t-u)**2,k),4)); rf=np.sqrt(gblur(block((f-u)**2,k),4)); r=rf[8:-8,8:-8]/np.maximum(rl[8:-8,8:-8],1e-6)
    o['local_amp_ratio_p10_50_90']=[round(float(x),3) for x in np.percentile(r,[10,50,90])]
    out[f'{2*k}m']=o
    np.save(f'refined{2*k}.npy',F.astype(np.float32))
print(json.dumps(out,indent=1)); json.dump(out,open('proto.json','w'),indent=1)
