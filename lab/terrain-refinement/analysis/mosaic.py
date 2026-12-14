import sys,glob,os,numpy as np,rasterio
src=sys.argv[1]; out=sys.argv[2]
fs=sorted(glob.glob(os.path.join(src,'*.tif')))
ks=[]
for f in fs:
    b=os.path.basename(f).split('_')[2]; e,n=map(int,b.split('-')); ks.append((e,n,f))
E=sorted({k[0] for k in ks}); N=sorted({k[1] for k in ks})
print('east km',E[0],E[-1],'north km',N[0],N[-1],len(ks))
with rasterio.open(ks[0][2]) as r: print(r.res,r.width,r.height,r.dtypes,r.crs, r.nodata)
W=(E[-1]-E[0]+1)*500; H=(N[-1]-N[0]+1)*500
m=np.full((H,W),np.nan,np.float32)
for e,n,f in ks:
    with rasterio.open(f) as r:
        a=r.read(1).astype(np.float32)
        if r.nodata is not None: a[a==r.nodata]=np.nan
    y0=(N[-1]-n)*500; x0=(e-E[0])*500
    m[y0:y0+500,x0:x0+500]=a
np.save(out,m); print(m.shape,'nan frac',np.isnan(m).mean(),'min',np.nanmin(m),'max',np.nanmax(m))
print('origin E',E[0]*1000,'N top',(N[-1]+1)*1000)
