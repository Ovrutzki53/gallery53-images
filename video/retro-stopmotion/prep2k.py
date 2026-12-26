import cv2,numpy as np
U=1080/768;S=(1080,1935)
f=[]
for i in range(3):
    h=cv2.resize(cv2.imread(f'/home/claude/k{i}.jpg'),S,interpolation=cv2.INTER_AREA).astype(np.float32)
    o=cv2.resize(cv2.imread(f'/home/claude/gallery53-images/out/s03-retro-stop-hands-f/scene-{i}.jpg'),S,interpolation=cv2.INTER_CUBIC).astype(np.float32)
    B=lambda x:cv2.GaussianBlur(x,(0,0),45)
    f.append(h-B(h)+B(o))   # keep new detail, original colour
g=[cv2.cvtColor(np.clip(x,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY) for x in f]
m=np.zeros_like(g[0]);m[int(460*U):int(1040*U),int(270*U):int(505*U)]=255
for i in(0,1):
    W=np.eye(2,3,dtype=np.float32);cc,W=cv2.findTransformECC(g[2],g[i],W,cv2.MOTION_AFFINE,(3,200,1e-7),m,5);print(i,round(cc,5),W.round(4).tolist())
    f[i]=cv2.warpAffine(f[i],W,S,flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
R=lambda a,b:np.clip((np.arange(1080)-a*U)/((b-a)*U),0,1)[None,:,None].astype(np.float32)
r=R(285,312);r2=R(510,518)
p=f[2]*(1-r)+f[0]*r
np.savez('/home/claude/st2k.npz',plate=p,a=f[0]*(1-r)+p*r,b=f[1]*(1-r)+p*r,c=p*(1-r2)+f[2]*r2)
