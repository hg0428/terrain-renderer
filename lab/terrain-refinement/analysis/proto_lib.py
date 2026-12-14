import numpy as np
from measure_lib import *
def gblur(a,s):
    r=int(3*s); x=np.arange(-r,r+1); g=np.exp(-x*x/(2*s*s)); g/=g.sum()
    a=np.apply_along_axis(lambda v: np.convolve(np.pad(v,r,mode='edge'),g,'valid'),0,a)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v,r,mode='edge'),g,'valid'),1,a)
def project(D,k): return D-catmull_up(block(D,k),k)
def oriented_noise(shape,s_px,H,theta,stretch,seed):
    # field elongated along direction theta (feature long axis), aspect = stretch
    rng=np.random.default_rng(seed)
    n0,n1=shape; f0=np.fft.fftfreq(n0); f1=np.fft.rfftfreq(n1); FY,FX=np.meshgrid(f0,f1,indexing='ij')
    # rotate frequency into (along, across) of the long axis; long axis => low frequency along it
    ca,sa=np.cos(theta),np.sin(theta); fa=FX*ca+FY*sa; fc=-FX*sa+FY*ca
    fr=np.hypot(fa*stretch**0.5, fc/stretch**0.5)
    lam=1/np.maximum(fr,1e-9); amp=np.where(lam<=4*s_px, lam**(H+1.0),0.0); amp[0,0]=0
    w=rng.standard_normal(FX.shape)+1j*rng.standard_normal(FX.shape)
    return np.fft.irfft2(w*amp,s=shape)
def refine(U,c,k,stretch=1.0,H=1.0,C=0.52,nb=8,seed=11):
    hp=c-gblur(c,1.0); rho=np.sqrt(gblur(hp*hp,4.0)); RHO=catmull_up(rho,k)
    _,gx,gy=slope_deg(U,2.0)
    # contour direction (long axis of ledges) = perpendicular to gradient; smooth by source scale
    ang=np.arctan2(gy,gx)+np.pi/2; c2=gblur(np.cos(2*ang),k); s2=gblur(np.sin(2*ang),k); th=0.5*np.arctan2(s2,c2)  # axial
    t=(th%np.pi)/np.pi*nb; i0=np.floor(t).astype(int)%nb; fr=t-np.floor(t)
    N=np.zeros_like(U)
    fields=[oriented_noise(U.shape,k,H,np.pi*b/nb,stretch,seed+b) for b in range(nb)]
    fields=[f/f.std() for f in fields]
    for b in range(nb):
        N+=np.where(i0==b,1-fr,0)*fields[b]+np.where((i0+1)%nb==b,fr,0)*fields[b]
    N=project(N,k); N/=N.std()
    return U+project(C*RHO*N,k)
def refine_int(U,c,k,sigma=0.0,corr=1.0,H=1.0,C=0.52,seed=11):
    hp=c-gblur(c,1.0); rho=np.sqrt(gblur(hp*hp,4.0)); RHO=catmull_up(rho,k)
    N=oriented_noise(U.shape,k,H,0.0,1.0,seed); N=project(N,k); N/=N.std()
    if sigma>0:
        rng=np.random.default_rng(seed+99); g=smooth_field(rng.standard_normal(U.shape),corr*k); g/=g.std()
        mm=np.exp(sigma*g); N=N*mm; N=project(N,k); N/=N.std()
    return U+project(C*RHO*N,k)

def smooth_field(w,sig):
    n0,n1=w.shape; f0=np.fft.fftfreq(n0); f1=np.fft.rfftfreq(n1); FY,FX=np.meshgrid(f0,f1,indexing='ij')
    return np.fft.irfft2(np.fft.rfft2(w)*np.exp(-2*(np.pi*sig)**2*(FX**2+FY**2)),s=w.shape)
