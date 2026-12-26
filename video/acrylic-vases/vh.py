import cv2,numpy as np,sys
sys.path.insert(0,'/home/claude');z=np.load('/home/claude/v.npz');f,e=z['f'],z['e'];A=np.load('/home/claude/vA.npy')
g=lambda x:cv2.resize(cv2.cvtColor(np.clip(x,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
m=np.zeros((1376,768),np.uint8);m[700:970,100:670]=255
out={}
for k in(2,3):
    h=cv2.imread(f'/home/claude/gallery53-images/out/s10-vases-hands/scene-{k-1}.jpg').astype(np.float32)
    am=A[:k].max(0)[:,:,None];ref=e*(1-am)+f*am
    M=np.eye(2,3,dtype=np.float32);cc,M=cv2.findTransformECC(g(ref),g(h),M,cv2.MOTION_AFFINE,(3,300,1e-7),m,5);M[:,2]/=.5
    h=cv2.warpAffine(h,M,(1536,2752),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    # smooth tone field from wall areas
    d=ref-h;w=(np.abs(d).max(2)<16).astype(np.float32)[:,:,None];b=lambda x:cv2.GaussianBlur(x,(0,0),70)
    fld=b(d*w)/(b(w[:,:,0])[:,:,None]+1e-3);h=h+fld;print(k,round(cc,4),M.round(3).tolist())
    D=np.abs(h-e).max(2);D=cv2.GaussianBlur(D,(0,0),1.1);a=np.clip((D-12)/22,0,1)
    core=(D>28).astype(np.uint8);core[1392:]=0;x0=[0,0,475,805][k];core[:,:x0]=0
    core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,np.ones((13,13),np.uint8));n,l,s,_=cv2.connectedComponentsWithStats(core);i=1+np.argmax(s[1:,4]);kp=(l==i).astype(np.uint8);print(s[i])
    # fill interior holes
    inv=1-kp;n2,l2,s2,_=cv2.connectedComponentsWithStats(inv)
    for j in range(1,n2):
        if s2[j,4]<2500: kp[l2==j]=1
    kp2=cv2.dilate(kp,np.ones((7,7),np.uint8));inn=cv2.erode(kp,np.ones((9,9),np.uint8))
    a=np.maximum(a*cv2.GaussianBlur(kp2.astype(np.float32),(0,0),1.5),inn);a[1392:]=0
    out[f'h{k}']=h;out[f'a{k}']=a
np.savez('/home/claude/vh.npz',**out)
G=lambda k:out[f'h{k}']*out[f'a{k}'][:,:,None]+np.float32([0,200,0])*(1-out[f'a{k}'][:,:,None])
cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([G(2)[600:1500,400:],G(3)[600:1500,400:]]),None,fx=.75,fy=.75))
cv2.imwrite('/home/claude/y.jpg',np.hstack([out['h2'][1050:1420,460:860],out['h3'][1050:1420,780:1180]]))
