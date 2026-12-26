import cv2,numpy as np
R='/home/claude/gallery53-images/out/'
S=(1080,1935);a,b=[cv2.resize(cv2.imread(R+f),S,interpolation=cv2.INTER_AREA).astype(np.float32) for f in('s06-lamp-off/scene-0.jpg','s07-lamp-on/scene-0.jpg')]
g=lambda x:cv2.createCLAHE(3,(8,8)).apply(cv2.cvtColor(x.astype(np.uint8),cv2.COLOR_BGR2GRAY))
W=np.eye(2,3,dtype=np.float32);cc,W=cv2.findTransformECC(g(a),g(b),W,cv2.MOTION_AFFINE,(3,300,1e-7),None,5);print(cc,W)
b=cv2.warpAffine(b,W,S,flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
np.savez('/home/claude/lamp.npz',a=a[8:1928],b=b[8:1928])
d=np.abs(a-b)[8:1928]
cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([a[8:1928],b[8:1928],d]),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
