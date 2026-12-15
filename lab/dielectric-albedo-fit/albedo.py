import numpy as np
def fitab(x,y):
    x2=x*x;y2=y*y
    c=[(0.1003,0.9345,1,1),(-0.6303,-2.323,-1.765,0.2281),(9.748,2.229,8.263,15.94),(-2.038,-3.748,11.53,-55.83),(29.34,1.424,28.96,13.08),(-8.245,-0.7684,-7.507,41.26),(-26.44,1.436,-36.11,54.9),(19.99,0.2913,15.86,300.2),(-5.448,0.6286,33.37,-285.1)]
    t=[1,x,y,x*y,x2,y2,x2*y,x*y2,x2*y2]
    r=[sum(c[i][k]*t[i] for i in range(9)) for k in range(4)]
    return min(max(r[0]/r[2],0),1),min(max(r[1]/r[3],0),1)
def fres(c,eta):
    c=np.clip(c,1e-6,1)
    s2=(1-c*c)/(eta*eta); ct=np.sqrt(np.clip(1-s2,0,1))
    rs=((c-eta*ct)/(c+eta*ct))**2; rp=((eta*c-ct)/(eta*c+ct))**2
    return 0.5*(rs+rp)
def f90(eta):
    f0=((eta-1)/(eta+1))**2
    inner=min(-1.440/eta**2+0.710/eta+0.668+0.0636*eta,1.0)
    outer=1-eta*eta*(1-inner)
    return min(max(f0+21*(outer-f0),f0),1.0)
def exact(nv,a,eta,n=1500):
    v=np.array([np.sqrt(1-nv*nv),0,nv])
    u=(np.arange(n)+0.5)/n
    cos_h=np.sqrt((1-u)/(1+(a*a-1)*u)); sin_h=np.sqrt(1-cos_h**2)
    ph=(np.arange(n)+0.5)/n*2*np.pi
    CH,PH=np.meshgrid(cos_h,ph); SH=np.sqrt(1-CH**2)
    h=np.stack([SH*np.cos(PH),SH*np.sin(PH),CH],-1)
    vh=h@v; l=2*vh[...,None]*h-v; ok=(l[...,2]>0)&(vh>0); nl=l[...,2]; a2=a*a
    G=2*nl*nv/(nl*np.sqrt(nv*nv+a2*(1-nv*nv))+nv*np.sqrt(nl*nl+a2*(1-nl*nl)))
    w=np.where(ok,G*vh/(nv*CH),0)
    return (w*fres(vh,eta)).mean(), w.mean()
if __name__=="__main__":
    print("eta nv alpha exact fit relerr")
    worst={}
    for eta in [1.1,1.33,1.5,2.0]:
        f0=((eta-1)/(eta+1))**2
        for a in [0.01,0.04,0.1,0.25,0.5,1.0]:
            row=[]
            for nv in [1.0,0.8,0.6,0.4,0.2,0.1]:
                e,_=exact(nv,a,eta); A,B=fitab(nv,a); f=f0*A+f90(eta)*B
                row.append((f-e)/e)
            print(eta,a,' '.join('%+6.1f%%'%(100*r) for r in row))
