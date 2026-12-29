import sys;sys.argv=['x']
exec(open('/home/claude/repo/clock2.py').read().split("SEQ=[]")[0])
import os
P=G_+'organic-posts/2027-01/';ta=ta*0
rng=np.random.default_rng(3);gr=cv2.GaussianBlur(rng.normal(0,1,(H,W)).astype(np.float32),(0,0),.8)*3.2
o=[]
for i,c in enumerate(['grey','pink','black','white'],1):
    x=np.clip(still(c,0)+gr[:,:,None],0,255).astype(np.uint8)[540:1890];cv2.imwrite(P+f'04-concrete-clock-{i}-{c}.jpg',x,[1,94]);o.append(x)
cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack(o),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
