import numpy as np
def block(a,k):
    H,W=(a.shape[0]//k)*k,(a.shape[1]//k)*k
    return a[:H,:W].reshape(H//k,k,W//k,k).mean((1,3))
def catmull_up(c,k):
    H,W=c.shape; fy=(np.arange(H*k)+0.5)/k-0.5; fx=(np.arange(W*k)+0.5)/k-0.5
    def w(t): return np.stack([((-t+2)*t-1)*t/2,(((3*t-5)*t)*t+2)/2,((-3*t+4)*t+1)*t/2,(t-1)*t*t/2],-1)
    def axis(n,f):
        i=np.floor(f).astype(int); t=f-i; return np.clip(i[:,None]+np.arange(-1,3),0,n-1),w(t)
    iy,wy=axis(H,fy); ix,wx=axis(W,fx)
    tmp=np.einsum('yk,ykx->yx',wy,c[iy]); return np.einsum('xk,yxk->yx',wx,tmp[:,ix])
def slope_deg(h,dx):
    gy,gx=np.gradient(h,dx); return np.degrees(np.arctan(np.hypot(gx,gy))),gx,gy
def lap(U,k):
    return (np.roll(U,k,0)+np.roll(U,-k,0)+np.roll(U,k,1)+np.roll(U,-k,1)-4*U)/4.0
def band_rms(R,dx=2.0):
    n=min(R.shape[0],R.shape[1],2048); n=1<<(n.bit_length()-1); Z=R[:n,:n]-R[:n,:n].mean()
    w=np.outer(np.hanning(n),np.hanning(n)); P=np.abs(np.fft.fft2(Z*w))**2/(w**2).sum()/ (n*n)  # so sum(P)=mean(Z^2) approx
    f=np.fft.fftfreq(n,dx); fr=np.hypot(*np.meshgrid(f,f))
    edges=[0,1/256,1/128,1/64,1/32,1/16,1/8,1/4+1e-9]
    out={f'{(1/b):.0f}-{(1/a if a>0 else float("inf")):.0f}m':round(float(np.sqrt(P[(fr>=a)&(fr<b)].sum())),3) for a,b in zip(edges,edges[1:])}
    out['total']=round(float(np.sqrt(P.sum())),3); out['direct_rms']=round(float(Z.std()),3); return out
