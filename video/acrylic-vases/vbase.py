import cv2,numpy as np
R='/home/claude/gallery53-images/out/';W0,H0=1536,2752
f=cv2.imread(R+'s08-vases-full/scene-0.jpg').astype(np.float32);e=cv2.imread(R+'s09-vases-empty/scene-0.jpg').astype(np.float32)
g=lambda x:cv2.cvtColor(np.clip(x,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY)
s=.5;G=lambda x:cv2.resize(g(x),None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
m=np.zeros((H0//2,W0//2),np.uint8);m[690:970,100:680]=255
M=np.eye(2,3,dtype=np.float32);cc,M=cv2.findTransformECC(G(f),G(e),M,cv2.MOTION_AFFINE,(3,300,1e-7),m,5);M[:,2]/=s;print(cc,M.round(4).tolist())
e=cv2.warpAffine(e,M,(W0,H0),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
B=lambda x:cv2.GaussianBlur(x,(0,0),60)
# match wall/table tone away from flowers
k=np.median(f[300:850],(0,1))-np.median(e[300:850],(0,1));print('tone',k);e=e+k
np.savez('/home/claude/v.npz',f=f,e=e)
cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([f,e,np.abs(f-e)*2])[850:2050],None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA))
