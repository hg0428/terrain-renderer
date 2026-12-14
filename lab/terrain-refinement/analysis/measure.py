import numpy as np, json
T=np.load('truth2m.npy').astype(np.float64)
def block(a,k):
    H,W=(a.shape[0]//k)*k,(a.shape[1]//k)*k
    return a[:H,:W].reshape(H//k,k,W//k,k).mean((1,3))
def catmull_up(c,k):
    # sample centres: coarse cell i centre at fine (i+0.5)*k-0.5
    H,W=c.shape; fy=(np.arange(H*k)+0.5)/k-0.5; fx=(np.arange(W*k)+0.5)/k-0.5
    def w(t):
        return np.stack([((-t+2)*t-1)*t/2,(((3*t-5)*t)*t+2)/2,((-3*t+4)*t+1)*t/2,(t-1)*t*t/2],-1)
    def axis(n,f):
        i=np.floor(f).astype(int); t=f-i; idx=np.clip(i[:,None]+np.arange(-1,3),0,n-1); return idx,w(t)
    iy,wy=axis(H,fy); ix,wx=axis(W,fx)
    tmp=np.einsum('yk,ykx->yx',wy,c[iy])          # (Hk, W)
    return np.einsum('xk,yxk->yx',wx,tmp[:,ix])
def slope_deg(h,dx):
    gy,gx=np.gradient(h,dx); return np.degrees(np.arctan(np.hypot(gx,gy))),gx,gy
res={}
for k in (4,16):
    c=block(T,k); U=catmull_up(c,k); Tc=T[:U.shape[0],:U.shape[1]]
    m=8*k  # trim borders
    Tc=Tc[m:-m,m:-m]; U=U[m:-m,m:-m]; R=Tc-U
    sU,gx,gy=slope_deg(U,2.0); sT,_,_=slope_deg(Tc,2.0)
    out={'source_m':2*k,'residual_rms_m':float(R.std()),'residual_p99_abs_m':float(np.percentile(abs(R),99))}
    bins=[0,10,20,30,40,50,60,90]; out['rms_by_source_slope']={}
    for a,b in zip(bins,bins[1:]):
        s=(sU>=a)&(sU<b); 
        if s.mean()>0.002: out['rms_by_source_slope'][f'{a}-{b}']=[round(float(R[s].std()),3),round(float(s.mean()),3)]
    for th in (30,45,60,70):
        out[f'frac_slope_gt{th}']={'truth':round(float((sT>th).mean()),4),'interp':round(float((sU>th).mean()),4)}
    # anisotropy: residual gradient along vs across source downslope direction
    ry,rx=np.gradient(R,2.0); g=np.hypot(gx,gy); s=(sU>15)
    ux,uy=gx/np.maximum(g,1e-9),gy/np.maximum(g,1e-9)
    along=(rx*ux+ry*uy)[s]; across=(-rx*uy+ry*ux)[s]
    out['residual_grad_rms_along_downslope']=float(along.std()); out['residual_grad_rms_across']=float(across.std())
    # ridges vs valleys: residual skew conditioned on source curvature (laplacian)
    lap=(np.roll(U,1,0)+np.roll(U,-1,0)+np.roll(U,1,1)+np.roll(U,-1,1)-4*U)/4.0
    q=np.percentile(lap,[10,90])
    out['residual_mean_where_convex']=float(R[lap<q[0]].mean()); out['residual_mean_where_concave']=float(R[lap>q[1]].mean())
    def skew(x): x=x-x.mean(); return float((x**3).mean()/x.std()**3)
    out['residual_skew']=skew(R)
    # radially averaged power spectrum of residual (1D), wavelengths in m
    Z=R[:2048,:2048]; Z=Z-Z.mean(); P=np.abs(np.fft.fft2(Z*np.outer(np.hanning(2048),np.hanning(2048))))**2
    f=np.fft.fftfreq(2048,2.0); fr=np.hypot(*np.meshgrid(f,f)); 
    edges=np.array([1/64,1/32,1/16,1/8,1/4.01]) if k==4 else np.array([1/256,1/128,1/64,1/32,1/16,1/8,1/4.01])
    out['residual_band_rms_m']={f'{1/a:.0f}-{1/b:.0f}m':round(float(np.sqrt(P[(fr>=a)&(fr<b)].sum())/2048*np.sqrt(8/3)),3) for a,b in zip(edges,edges[1:])}
    res[f'{2*k}m']=out
    np.save(f'resid{2*k}.npy',R.astype(np.float32)); np.save(f'up{2*k}.npy',U.astype(np.float32))
print(json.dumps(res,indent=1))
json.dump(res,open('measure.json','w'),indent=1)
