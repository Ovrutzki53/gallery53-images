import cv2,numpy as np
O='/home/claude/gallery53-images/out/s03-retro-stop-hands-f/scene-%d.jpg'
f=[cv2.imread(O%i).astype(np.float32) for i in range(3)]
# align to frame 2 on calendar body
g=[cv2.cvtColor(x.astype(np.uint8),cv2.COLOR_BGR2GRAY) for x in f]
m=np.zeros_like(g[0]);m[460:1040,270:505]=255
for i in (0,1):
    W=np.eye(2,3,dtype=np.float32);cc,W=cv2.findTransformECC(g[2],g[i],W,cv2.MOTION_AFFINE,(3,200,1e-7),m,5);print(i,cc,W.round(4).tolist())
    f[i]=cv2.warpAffine(f[i],W,(768,1376),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
ramp=lambda a,b:np.clip((np.arange(768)-a)/(b-a),0,1)[None,:,None].astype(np.float32)
r=ramp(285,312)
# plate: left from frame2, right from frame0
plate=f[2]*(1-r)+f[0]*r
fr=[f[0]*(1-r)+plate*r, f[1]*(1-r)+plate*r, None]
r2=ramp(510,518); fr[2]=plate*(1-r2)+f[2]*r2
np.savez('/home/claude/st.npz',plate=plate,a=fr[0],b=fr[1],c=fr[2])
cv2.imwrite('/home/claude/x.png',np.hstack([plate]+fr)[:, :][400:1100])
cv2.imwrite('/home/claude/y.png',cv2.resize(plate[540:900,300:520].astype(np.uint8),None,fx=5,fy=5,interpolation=3))
