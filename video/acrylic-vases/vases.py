import cv2,numpy as np,subprocess,sys,os,wave
from PIL import Image,ImageDraw,ImageFont
z=np.load('/home/claude/v.npz');f,e=z['f'],z['e'];A=np.load('/home/claude/vA.npy');H=np.load('/home/claude/vh.npz')
Hh,Ww=2752,1536;RIM=1388;pad=420
# clean plate bottom: remove faint vertical streaks
def debot(x):
    b=cv2.GaussianBlur(x,(0,0),45);w=np.clip((np.arange(Hh)-1880)/220.,0,1)[:,None,None];rng=np.random.default_rng(1);return x*(1-w)+(b+rng.normal(0,1.2,(Hh,Ww,1)))*w
e=debot(e)
def above(rgb,a):                       # premultiplied layer, extended below rim with synthetic stem
    a=a.copy();a[RIM:]=0;return rgb*a[:,:,None],a
def cen(k,ys):
    out=[]
    for y in ys:
        w=np.where(A[k][y]>.5,A[k][y],0)
        if k==3 and y>=RIM: w=w*(np.arange(Ww)>1175)
        out.append((np.arange(Ww)*w).sum()/max(1e-3,w.sum()) if w.sum()>4 else np.nan)
    return np.array(out)
SL={}
for k in(1,2,3):
    ys=np.arange(1410,1720);c=cen(k,ys);g=np.isfinite(c);p=np.polyfit(ys[g],c[g],1)
    for _ in range(4): r=np.abs(c-np.polyval(p,ys));gg=g&(r<9);p=np.polyfit(ys[gg],c[gg],1)
    SL[k]=p
print('stem lines',{k:v.round(3).tolist() for k,v in SL.items()})
def stemfill(k):                        # smooth stem continuing along the in-tube direction
    ys=np.arange(1336,1364);c=cen(k,ys);hw=22;prof=np.zeros((2*hw,3),np.float32);pa=np.zeros(2*hw,np.float32);xs=np.arange(-hw,hw)
    for y,cx in zip(ys,c):
        pa+=np.interp(cx+xs,np.arange(Ww),A[k][y])/len(ys)
        for j in range(3): prof[:,j]+=np.interp(cx+xs,np.arange(Ww),f[y,:,j]*A[k][y])/len(ys)
    P=np.zeros_like(f);Q=np.zeros((Hh,Ww),np.float32);c0=np.nanmean(c[-6:]);y0=1356;rng=np.random.default_rng(k);nz=cv2.GaussianBlur(rng.normal(0,1,(RIM+pad-y0,2*hw)).astype(np.float32),(0,0),1.3)*9
    for y in range(y0,RIM+pad):
        cx=c0+SL[k][0]*(y-1361);X=np.arange(int(cx)-hw+1,int(cx)+hw-1);q=X-cx;al=np.interp(q,xs,pa);Q[y,X]=al
        for j in range(3): P[y,X,j]=np.clip(np.interp(q,xs,prof[:,j])+al*np.interp(q,xs,nz[y-y0]),0,255)
    return P,Q
def over(b,t): (pb,ab),(pt,at)=b,t;return pt+pb*(1-at[:,:,None]),at+ab*(1-at)
L={}
for k,hk in((1,2),(2,3)):               # ranunculus, poppy: generated flower+hand group
    a=H[f'a{hk}'].copy();a[1374:]=0;P=np.clip(H[f'h{hk}']-(1-a[:,:,None])*e,0,255)*(a[:,:,None]>0)
    L[k]=over(stemfill(k),(P,a))
# anemone: reuse the hand from the poppy frame
h,a=H['h3'].astype(np.float32),H['a3'].copy();fl=(A[2]>.04).astype(np.uint8);fl=cv2.dilate(fl,np.ones((9,9),np.uint8));fl[1392:]=0
x0,y0,x1,y1=860,1050,1130,1340;crop=np.clip(h[y0:y1,x0:x1],0,255).astype(np.uint8);inside=(a[y0:y1,x0:x1]>.5).astype(np.uint8)
stem=fl[y0:y1,x0:x1].copy();headbot=1128-y0;ip=cv2.inpaint(crop,stem*255,5,cv2.INPAINT_TELEA)
hand=h.copy();hand[y0:y1,x0:x1]=np.where(stem[:,:,None]>0,ip,crop)
ha=a.copy();ha[:1128][fl[:1128]>0]=0
# stem strip belongs to the hand only where hand lies on both sides
for y in range(1128,1392):
    xs=np.nonzero(fl[y])[0]
    if len(xs):
        l,r=xs[0],xs[-1];both=a[y,max(0,l-14):l-3].mean()>.8 and a[y,r+3:r+14].mean()>.8
        ha[y,l:r+1]=1 if both else 0
ha=np.where(ha>0,cv2.GaussianBlur(ha,(0,0),1.0),0)
dx,dy=328,-6;S=np.float32([[1,0,dx],[0,1,dy]]);wp=lambda v:cv2.warpAffine(v.astype(np.float32),S,(Ww,Hh))
HP,HA=wp(hand*ha[:,:,None]),wp(ha)
T=np.zeros((Hh,Ww),np.uint8);cv2.fillPoly(T,[np.int32([(928,1276),(938,1257),(985,1233),(1040,1212),(1095,1228),(1062,1276),(1000,1307),(950,1318),(931,1304)])],255);T=cv2.GaussianBlur(T,(0,0),2)/255.;TA=wp(ha*T);TP=wp(hand*(ha*T)[:,:,None])
dd=np.abs(f-e).max(2);sol=cv2.erode((A[3]>.9).astype(np.uint8),np.ones((9,9),np.uint8));ab=np.maximum(np.clip((dd-10)/85,0,1),sol)*(A[3]>0);ab[1366:]=0;abP=np.clip(f-(1-ab[:,:,None])*e,0,255)*(ab[:,:,None]>0)
L[3]=over(over(over((HP,HA),stemfill(3)),(abP,ab)),(TP,TA))
# final resting flowers + in-tube stems
def tube(k):
    a=A[k].copy();a[:RIM]=0;Y,X=np.mgrid[0:Hh,0:Ww];cx=np.polyval(SL[k],Y);c=np.clip(19-np.abs(X-cx),0,3)/3;end=1752;c=c*np.clip((end-Y-(np.abs(X-cx)/14)**2*7)/4,0,1);a=(a*c).astype(np.float32);return f*a[:,:,None],a
def rest(k): a=A[k];return f*a[:,:,None],a
S1=(1080,1935);dn=lambda v:cv2.resize(v.astype(np.float32),S1,interpolation=cv2.INTER_AREA);U=1080/1536
E0=dn(e);LL={k:(dn(p),dn(a)) for k,(p,a) in L.items()};TT={k:tuple(map(dn,tube(k))) for k in(1,2,3)};RR={k:tuple(map(dn,rest(k))) for k in range(4)}
rim=RIM*U
def F(p,s): return ImageFont.truetype('/home/claude/repo/'+p,s,layout_engine=ImageFont.Layout.RAQM)
im=Image.new('RGBA',(1080,1920),(0,0,0,0));d=ImageDraw.Draw(im);c='#1F3042'
d.text((980,300),'אגרטל עמוד מאקריליק',font=F('Bell.ttf',76),fill=c,anchor='ra',direction='rtl');d.text((980,390),'סט של ארבעה',font=F('Bell.ttf',46),fill=c,anchor='ra',direction='rtl');d.text((100,320),'GALLERY 53',font=F('Marc.ttf',36),fill=c,anchor='la')
O=np.array(im);oa=O[:,:,3:]/255.;oc=O[:,:,2::-1].astype(np.float32)
E0=E0.copy();E0[8:1928]=E0[8:1928]*(1-oa)+oc*oa
put=lambda b,P,a:b*(1-a[:,:,None])+P
sh=lambda v,y,k:cv2.warpAffine(v,np.float32([[1,0,y*SL[k][0]],[0,1,y]]),S1,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
IN={1:(.8,1.75,2.05),2:(2.35,3.3,3.6),3:(3.9,4.85,5.15)};DUR=8.;FPS=30;RISE=125
ease=lambda x:0. if x<=0 else 1. if x>=1 else x*x*x*(x*(6*x-15)+10)
yr=np.clip(np.arange(1935)-rim+.5,0,1).astype(np.float32)[:,None]   # 1 below rim
stat={}
def frame(t):
    done=[0]+[k for k in(1,2,3) if t>=IN[k][2]];act=[k for k in(1,2,3) if IN[k][0]<=t<IN[k][2]]
    key=len(done)
    if key not in stat:
        b=E0
        for k in done:b=put(b,*RR[k])
        stat[key]=b
    b=stat[key]
    for k in act:
        y=-RISE*(1-ease((t-IN[k][0]-.12)/(IN[k][1]-IN[k][0]-.12)))
        P,a=TT[k];P,a=sh(P,y,k),sh(a,y,k)*yr;b=put(b,P*yr[:,:,None],a)
        P,a=LL[k];P,a=sh(P,y,k)*(1-yr)[:,:,None],sh(a,y,k)*(1-yr);b=put(b,P,a)
    q=b[8:1928];return np.clip(q,0,255).astype(np.uint8)
if 't' in sys.argv:
    cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([frame(t) for t in(.3,.95,1.3,1.9,3.5)]),None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA));cv2.imwrite('/home/claude/y.jpg',np.hstack([frame(t)[600:1340,300:] for t in(1.2,4.4,5.0)]));sys.exit()
sr=48000;n=int(DUR*sr);W=np.zeros(n);tt=np.arange(n)/sr
def note(t,g,fq):
    m=int(1.6*sr);x=np.arange(m)/sr;y=(np.sin(2*np.pi*fq*x)*np.exp(-x*4.2)+.28*np.sin(2*np.pi*fq*2.76*x)*np.exp(-x*11)+.1*np.sin(2*np.pi*fq*5.4*x)*np.exp(-x*26))*np.minimum(1,x/.003);i=int(t*sr);m=min(m,n-i);W[i:i+m]+=g*y[:m]
for k,fq in((1,440.),(2,554.37),(3,659.26)): note(IN[k][1]-.1,1,fq)
for j,fq in enumerate((220.,440.,554.37,659.26,880.)): note(5.25+.05*j,.42,fq)
W*=np.minimum(1,(DUR-tt)/.7);W*=.36/np.abs(W).max();w=wave.open('/home/claude/vases.wav','wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes((W*32767).astype('<i2').tobytes());w.close()
D='/home/claude/gallery53-images/meta-creatives/2027-01-launch/03-acrylic-vases/';os.makedirs(D,exist_ok=True)
P=[subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 1080x{b-a} -r {FPS} -i - -i /home/claude/vases.wav -c:v libx264 -crf 15 -preset veryfast -pix_fmt yuv420p -c:a aac -b:a 160k -ac 2 -movflags +faststart {D}g53-acrylic-vases-set-{q}.mp4'.split(),stdin=subprocess.PIPE) for q,a,b in(('story-9x16',0,1920),('feed-4x5',258,1608))]
for i in range(int(DUR*FPS)):
    x=frame(i/FPS)
    for p,(a,b) in zip(P,((0,1920),(258,1608))):p.stdin.write(x[a:b].tobytes())
for p in P:p.stdin.close();p.wait()
