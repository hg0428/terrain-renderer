import sys,json,numpy as np,rasterio
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_origin, from_bounds
T=np.load(sys.argv[1]); out=sys.argv[2]
W,S,E,N=9.3,47.21,9.39,47.29; w,h=3240,4320
dst=np.full((h,w),np.nan,np.float32)
reproject(T,dst,src_transform=from_origin(2740000,1240000,2.0,2.0),src_crs='EPSG:2056',src_nodata=np.nan,
          dst_transform=from_bounds(W,S,E,N,w,h),dst_crs='EPSG:4326',dst_nodata=np.nan,resampling=Resampling.cubic)
print('nan',np.isnan(dst).mean(),np.nanmin(dst),np.nanmax(dst))
dst.astype('<f4').tofile(out)
json.dump({"version":1,"coordinate_system":"EPSG:4326","units":"m","width":w,"height":h,"bounds":[W,S,E,N],
 "source":"Source: Federal Office of Topography swisstopo (swissALTI3D), modified: mosaicked and reprojected to 0.1 x 0.0667 arcsec, cubic",
 "provenance":{"inputs":[{"name":"target/regional-elevation/swissalti3d-2m/*.tif (100 tiles, newest year per tile)","bytes":None,"sha256":None}]}},
 open(out.replace('.f32','.json'),'w'),indent=1)
