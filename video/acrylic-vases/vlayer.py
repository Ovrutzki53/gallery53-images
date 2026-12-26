import cv2,numpy as np
z=np.load('/home/claude/v.npz');f,e=z['f'],z['e']
d=np.abs(f-e).max(2);d=cv2.GaussianBlur(d,(0,0),1.2)
a=np.clip((d-9)/22,0,1)
# keep only blobs connected to flowers/stems
core=(d>26).astype(np.uint8);core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8));n,l,s,_=cv2.connectedComponentsWithStats(core)
X=[(90,470),(470,770),(800,1085),(1140,1450)]   # flower columns, full-res x
A=[]
for x0,x1 in X:
    keep=np.zeros_like(core)
    for i in range(1,n):
        x,y,w,h,ar=s[i]
        if ar>900 and x+w/2>x0 and x+w/2<x1 and y>850 and y<1700 and x>x0-20 and x+w<x1+20: keep|=(l==i).astype(np.uint8)
    keep=cv2.dilate(keep,np.ones((11,11),np.uint8)).astype(np.float32);A.append(a*cv2.GaussianBlur(keep,(0,0),2))
    ys,xs=np.nonzero(keep);print(xs.min(),xs.max(),ys.min(),ys.max())
A=np.stack(A)
np.save('/home/claude/vA.npy',A.astype(np.float32))
def comp(k):
    m=A[:k].max(0)[:,:,None];return e*(1-m)+f*m
if __name__=='__main__':
    for k in(1,2,3): cv2.imwrite(f'/home/claude/gallery53-images/video/vases-step{k}.jpg',np.clip(comp(k),0,255).astype(np.uint8),[1,94])
    cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([comp(k)[850:2050] for k in(1,2,3)]),None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA))
