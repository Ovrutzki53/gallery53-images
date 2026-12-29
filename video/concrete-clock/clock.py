import cv2,numpy as np,subprocess,sys,os
from PIL import Image,ImageDraw,ImageFont
G_='/home/claude/gallery53-images/';W,H=1080,1920;k=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
rd=lambda j:cv2.imread(G_+f'out/{j}/scene-0.jpg');A,Bh=rd('s12-clock-film'),rd('s13-clock-hand')
# align hand frame on the clock/floor area
g=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
m=np.zeros(A.shape[:2],np.uint8);m[1650:2400,300:1260]=255;Wm=np.eye(2,3,dtype=np.float32)
cc,Wm=cv2.findTransformECC(g(A),g(Bh),Wm,cv2.MOTION_EUCLIDEAN,(3,200,1e-7),m,5);print('ecc',round(cc,4),Wm.round(4).tolist())
Bh=cv2.warpAffine(Bh,Wm,(A.shape[1],A.shape[0]),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
dn=lambda x:cv2.resize(x,(1080,1935),interpolation=cv2.INTER_AREA)[8:1928];A,Bh=dn(A),dn(Bh)
def gc(img,sure,maybe,it=6):
    q=np.full(img.shape[:2],cv2.GC_BGD,np.uint8);q[maybe>0]=cv2.GC_PR_FGD;q[sure>0]=cv2.GC_FGD
    cv2.grabCut(img,q,None,np.zeros((1,65)),np.zeros((1,65)),it,cv2.GC_INIT_WITH_MASK);o=((q==1)|(q==3)).astype(np.uint8)*255
    o=cv2.morphologyEx(cv2.morphologyEx(o,cv2.MORPH_OPEN,k(7)),cv2.MORPH_CLOSE,k(9));n,l,st,_=cv2.connectedComponentsWithStats(o);return ((l==1+np.argmax(st[1:,4]))*255).astype(np.uint8)
s=1080/922;pt=lambda *p:np.int32([(x*s,y*s-8) for x,y in p])
sure=np.zeros((H,W),np.uint8);cv2.fillPoly(sure,[pt((455,875),(500,885),(712,1295),(240,1325),(212,1285))],255);sure=cv2.erode(sure,k(15))
may=np.zeros((H,W),np.uint8);cv2.fillPoly(may,[pt((435,840),(505,860),(740,1300),(720,1325),(240,1355),(190,1300),(195,1270))],255);may=cv2.dilate(may,k(13))
CM=gc(A,sure,may);_h=cv2.convexHull(cv2.findContours(CM,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0]);CM=np.zeros_like(CM);cv2.fillPoly(CM,[_h],255)
hsv=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2HSV)
def warm(x,t):  # skin / brass / wool chroma vs neutral concrete
    b,_,r=[c.astype(int) for c in cv2.split(cv2.GaussianBlur(x,(0,0),1.2))];return ((r-b)>t).astype(np.uint8)*255
br=cv2.bitwise_and(warm(A,24),sure);n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(br,cv2.MORPH_OPEN,k(3)));br=np.isin(l,[i for i in range(1,n) if st[i,4]>60]).astype(np.uint8)*255;br=cv2.dilate(br,k(5))
br2=cv2.dilate(cv2.bitwise_and(warm(Bh,24),cv2.dilate(br,k(9))),k(5))
D=cv2.GaussianBlur(cv2.absdiff(A,Bh).max(2),(0,0),1.5)
z=np.zeros((H,W),np.uint8);z[:int(730*1.5608)]=255      # hand zone: everything above the lowest fingertip
sk=((warm(Bh,38)>0)|((D>70)&(Bh.min(2)>120))).astype(np.uint8)*255;sk=cv2.bitwise_and(sk,z);sk=cv2.morphologyEx(sk,cv2.MORPH_OPEN,k(9))
HM=gc(Bh,cv2.erode(sk,k(13)),cv2.bitwise_and(cv2.dilate(sk,k(21)),z));HM=cv2.bitwise_or(HM,0)
f=lambda m,b=1.0:(cv2.GaussianBlur(m,(0,0),b)/255.).astype(np.float32)
# trim the contact shadow off the bottom of the matte, column by column
Ya=cv2.GaussianBlur(g(A),(0,0),1.).astype(np.float32);px=[];py=[]
for x in range(330,790):
    y0=int(1565+(x-287)*(-30/540));seg=Ya[y0-22:y0+26,x];px.append(x);py.append(y0-22+int(np.argmin(seg)))
px,py=np.array(px),np.array(py);p=np.polyfit(px,py,1)
for _ in range(6): r=np.abs(py-np.polyval(p,px));ok=r<max(3,np.median(r)*2);p=np.polyfit(px[ok],py[ok],1)
print('bottom line',p.round(3).tolist(),int(ok.sum()))
for x in range(W): CM[int(round(np.polyval(p,x)-1.5)):,x]=0
cv2.fillPoly(CM,[np.int32([(215,1500),(234,1514),(284,1567),(215,1610)])],0)
chroma=lambda x:(lambda c:c[2]-c[0])(cv2.split(cv2.GaussianBlur(x,(0,0),.7).astype(np.float32)))
cm=f(CM,.9);hm=f(HM)
near=f(cv2.dilate(br,k(7)),1.);near2=f(cv2.dilate(br2,k(7)),1.)
bm=np.clip((chroma(A)-26)/20,0,1)*near;bm2=np.clip((chroma(Bh)-26)/20,0,1)*near2
sk2=np.clip((chroma(cv2.GaussianBlur(Bh,(0,0),1.2))-34)/16,0,1);_c=cv2.morphologyEx((sk2>.5).astype(np.uint8)*255,cv2.MORPH_OPEN,k(9));sk2=np.minimum(sk2,f(cv2.dilate(_c,k(5)),1.));hmt=np.where(cm>.02,np.minimum(hm,sk2),hm)
if __name__=='__main__' and 'm' in sys.argv:
    v=lambda m:cv2.cvtColor(m,cv2.COLOR_GRAY2BGR);cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([v(CM),v(br),v(HM),Bh]),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA));sys.exit()
lin=lambda x:(x.astype(np.float32)/255)**2.2
LA,LB=lin(A),lin(Bh);Y=lambda x:x@np.float32([.07,.72,.21]);med=np.median(Y(LA)[cv2.erode(CM,k(25))>0])
COL={'grey':None,'pink':((163,167,206),1.0),'black':((62,58,57),1.05),'white':((216,226,231),.62)}   # BGR of lit concrete
def tint(L,col,mask):
    if COL[col] is None:return L
    c,ga=COL[col];c=lin(np.float32(c));r=(Y(L)/med)**ga;N=r[:,:,None]*c;N=np.where(N>.75,.75+.25*np.tanh((N-.75)/.25),N);return L*(1-mask[:,:,None])+N*mask[:,:,None]
F=lambda p,z:ImageFont.truetype('/home/claude/repo/'+p,z,layout_engine=ImageFont.Layout.RAQM)
im=Image.new('RGBA',(W,H),(0,0,0,0));d=ImageDraw.Draw(im);c='#F4EFE0'
d.text((100,452),'GALLERY 53',font=F('Marc.ttf',34),fill=c,anchor='la');d.text((100,512),'שעון שולחן מבטון',font=F('Bell.ttf',76),fill=c,anchor='la',direction='rtl');d.text((100,604),'בחמישה צבעים',font=F('Bell.ttf',46),fill=c,anchor='la',direction='rtl')
T=np.array(im);ta=T[:,:,3:].astype(np.float32)/255;tc=T[:,:,2::-1].astype(np.float32)
# placement jitter: every clock is set down very slightly differently
fall=f(cv2.dilate(CM,k(61)),16);Yg,Xg=np.mgrid[0:H,0:W].astype(np.float32);cx,cy=540.,1400.
def jit(x,j):
    dx,dy,a=map(float,j);a=float(np.deg2rad(a));u=Xg-cx;v=Yg-cy;mx=(Xg+fall*(-dx+a*v)).astype(np.float32);my=(Yg+fall*(-dy-a*u)).astype(np.float32);return cv2.remap(x,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
J={'grey':(0,0,0),'pink':(5,1,.35),'black':(-4,2,-.4),'white':(3,-1,.2)}
enc=lambda x:255*np.clip(x,0,1)**(1/2.2)
ch={}
def still(col,hand):      # hand: 0 none, 1 approaching, 2 touching
    if (col,hand) in ch:return ch[col,hand]
    if hand==2: I=jit(tint(LB,col,cm*(1-hmt)*(1-bm2)),J[col])
    else:
        I=jit(tint(LA,col,cm*(1-bm)),J[col])
        if hand==1:
            M=np.float32([[1,0,52],[0,1,-118]]);P=cv2.warpAffine(LB*hm[:,:,None],M,(W,H));a=cv2.warpAffine(hm,M,(W,H))
            sh=np.clip(Y(LB)/np.maximum(Y(LA),1e-3),.35,1.05)*(1-hm)+hm*.6;sh=cv2.GaussianBlur(sh,(0,0),22);sh=cv2.warpAffine(sh,M,(W,H),borderMode=cv2.BORDER_REPLICATE);sh=np.minimum(sh,1)*(1-cm)+cm
            I=I*sh[:,:,None]*(1-a[:,:,None])+P
    I=enc(I);I=I*(1-ta)+tc*ta if hand==0 else np.where(True,I*(1-ta*(1-(a if hand==1 else hm))[:,:,None])+tc*ta*(1-(a if hand==1 else hm))[:,:,None],I)
    ch[col,hand]=I;return I
SEQ=[];t=0
def add(c,h,dur):
    global t;SEQ.append((t,c,h));t+=dur
ORD=['grey','pink','black','white','grey']
add('grey',0,.7)
for a,b in zip(ORD,ORD[1:]): add(a,2,.3);add(b,2,.35);add(b,0,.7 if b!='grey' else 1.6)
DUR=round(t,2);FPS=30
rng=np.random.default_rng(3);GR=[cv2.GaussianBlur(rng.normal(0,1,(H,W)).astype(np.float32),(0,0),.8)*3.2 for _ in range(4)]
def frame(t):
    i=max(j for j,s in enumerate(SEQ) if t>=s[0]-1e-6);return np.clip(still(*SEQ[i][1:])+GR[int(t*10+1e-6)%4][:,:,None],0,255).astype(np.uint8)
if __name__=='__main__':
    print('dur',DUR)
    if 't' in sys.argv:
        cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([np.clip(still(*q),0,255).astype(np.uint8) for q in(('grey',0),('grey',2),('pink',2),('black',0),('white',0))]),None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA))
        cv2.imwrite('/home/claude/y.jpg',np.hstack([np.clip(still(*q),0,255).astype(np.uint8)[930:1620,200:880] for q in(('pink',2),('black',2),('white',0))]));sys.exit()
    D=G_+'meta-creatives/2027-01-launch/04-concrete-clock/'
    V=[(a,b,subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x{b-a} -r {FPS} -i - -c:v libx264 -crf 17 -preset medium -pix_fmt yuv420p -an -movflags +faststart {D}g53-concrete-clock-{n}.mp4'.split(),stdin=subprocess.PIPE)) for n,a,b in(('story-9x16',0,1920),('feed-4x5',370,1720))]
    for i in range(int(round(DUR*FPS))):
        x=cv2.cvtColor(frame(i/FPS),cv2.COLOR_BGR2RGB)
        for a,b,p in V:p.stdin.write(x[a:b].tobytes())
    for a,b,p in V:p.stdin.close();p.wait()
    for n,a,b in(('story-9x16',0,1920),('feed-4x5',370,1720)): cv2.imwrite(D+f'g53-concrete-clock-static-{n}.jpg',np.clip(still('pink',0)+GR[0][:,:,None],0,255).astype(np.uint8)[a:b],[1,94])
