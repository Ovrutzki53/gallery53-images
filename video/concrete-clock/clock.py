import cv2,numpy as np,subprocess,sys,os
from PIL import Image,ImageDraw,ImageFont
G_='/home/claude/gallery53-images/';src=cv2.imread(G_+'out/s11-clock-base/scene-0.jpg');u=1080/1536
O=7.5;P=lambda x,y:(x*u,y*u-O)
B=cv2.resize(src,(1080,1935),interpolation=cv2.INTER_AREA)[8:1928]
W,H=1080,1920;HX,HY=767,1804;TB,BASE,FR=1942,2126,2284
SIL=[(767,1222),(1274,2126),(260,2126)];LIP=[(767,1289),(1229,2082),(307,2082)];FLO=[(767,1360),(1160,2033),(378,2033)]
def poly(pts,scr=False,bl=0):
    m=np.zeros((H,W),np.uint8);q=np.array(pts if scr else [P(*p) for p in pts],np.float64);cv2.fillPoly(m,[np.round(q*16).astype(np.int32)],255,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),bl) if bl else m
# clock matte
mf='/home/claude/ck_m.npy'
if not os.path.exists(mf):
    g=np.full((H,W),cv2.GC_BGD,np.uint8);p=poly(SIL);k=lambda n:np.ones((n,n),np.uint8)
    g[cv2.dilate(p,k(25))>0]=cv2.GC_PR_BGD;g[p>0]=cv2.GC_PR_FGD;g[cv2.erode(p,k(41))>0]=cv2.GC_FGD
    cv2.grabCut(B,g,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK);m=((g==1)|(g==3)).astype(np.uint8)*255
    m=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_OPEN,k(9)),cv2.MORPH_CLOSE,k(15));np.save(mf,cv2.GaussianBlur(m,(0,0),1.1))
CM=cv2.GaussianBlur(cv2.dilate(np.load(mf),np.ones((5,5),np.uint8)),(0,0),.8);cm=(CM/255.).astype(np.float32)
lip=poly(LIP,bl=1.2)/255.;flo=poly(FLO,bl=2.5)/255.
def quad(a,b):return poly([LIP[a],LIP[b],FLO[b],FLO[a]],bl=2.5)/255.
bR,bB,bL=quad(0,1),quad(1,2),quad(2,0)
f32=lambda x:x.astype(np.float32)
lin=f32((B/255.)**2.2)
yy=np.arange(H)[:,None];tab=f32(np.clip(yy-(TB*u-O)+.5,0,1)*np.ones((1,W)));front=f32(np.clip((yy-(FR*u-O))/5+.5,0,1)*np.ones((1,W)));top=tab-front;wall=1-tab
def F(p,s): return ImageFont.truetype('/home/claude/repo/'+p,s,layout_engine=ImageFont.Layout.RAQM)
im=Image.new('RGBA',(W,H),(0,0,0,0));d=ImageDraw.Draw(im);c='#33230F'
d.text((980,318),'שעון שולחן מבטון',font=F('Bell.ttf',76),fill=c,anchor='ra',direction='rtl');d.text((980,408),'בלי ספרות',font=F('Bell.ttf',46),fill=c,anchor='ra',direction='rtl');d.text((100,338),'GALLERY 53',font=F('Marc.ttf',36),fill=c,anchor='la')
T=np.array(im);ta=f32(T[:,:,3:]/255.);tc=f32((np.array([15,35,51],np.float32)/255)**2.2)
DEP,GAP=230.,330.
def hull(pts): return cv2.convexHull(np.float32(pts))[:,0]
def ss(x): x=np.clip(x,0,1);return x*x*(3-2*x)
def light(p):                      # p 0..1 = 9:00 -> 18:00
    x=-.95+1.9*p;y=.30+.62*np.sin(np.pi*(.12+.8*p))**1.5;z=.62;v=np.array([x,y,z]);v/=np.linalg.norm(v)
    w=np.interp(p,[0,.22,.6,.82,1],[.55,.12,.1,.55,1.]);e=np.interp(p,[0,.5,1],[.75,1,1.25]);col=np.array([1-.60*w*e,1-.30*w*e,1.0+.06*w]);amb=np.array([1.04+.26*w,.97-.05*w,.94-.16*w])*(1-.12*w);k=np.interp(p,[0,.3,.7,1],[.95,1.08,1.08,.98])
    return v,col*k,amb
def shadows(L):
    lx,ly,lz=L;h3=[((x),(BASE-y),z) for x,y in SIL for z in(0,-DEP)]
    # wall: plane z=-(DEP+GAP)
    w=[(x-lx/lz*(z+DEP+GAP),TB-(h-ly/lz*(z+DEP+GAP))) for x,h,z in h3]
    w=np.array(w);wm=poly(hull(w),bl=9)
    kz=(BASE-TB)/(DEP+GAP);t=[(x-lx/ly*h,BASE+(z-lz/ly*h)*kz) for x,h,z in h3];tm=poly(hull(t),bl=5)
    return f32(wm/255.),f32(tm/255.)
def hand(m,ang,L,w0,w1,tail,off):
    a=np.deg2rad(ang);dx,dy=np.sin(a),-np.cos(a);nx,ny=-dy,dx;cx,cy=HX+off[0],HY+off[1]
    q=[(cx-dx*tail+nx*w0/2,cy-dy*tail+ny*w0/2),(cx+dx*L+nx*w1/2,cy+dy*L+ny*w1/2),(cx+dx*L-nx*w1/2,cy+dy*L-ny*w1/2),(cx-dx*tail-nx*w0/2,cy-dy*tail-ny*w0/2)]
    cv2.fillPoly(m,[np.round(np.array([P(*p) for p in q])*16).astype(np.int32)],255,cv2.LINE_AA,4);e=P(cx+dx*L,cy+dy*L);cv2.circle(m,(int(e[0]*16),int(e[1]*16)),int(w1/2*u*16),255,-1,cv2.LINE_AA,4)
HA=(154,34,27,0);MA=(240,17,12,0);rd=lambda S:(S[0]-3,S[1]*.42,S[2]*.42,0)
R=(slice(int(1500*u),int(2100*u)),slice(int(440*u),int(1100*u)))
hub=np.zeros((H,W),np.uint8);hc=P(HX,HY);cv2.circle(hub,(int(hc[0]*16),int(hc[1]*16)),int(41*u*16),255,-1,cv2.LINE_AA,4);hub=f32(cv2.GaussianBlur(hub,(0,0),.7)/255.)
brass=np.array([.05,.145,.245],np.float32)
def layer(p,q,off,ridge=False):                # motion-blurred coverage between day fractions p..q
    n=1 if abs(q-p)<1e-5 else 21;h=np.zeros((H,W),np.float32);mi=h.copy()
    for s in np.linspace(p,q,n):
        hr=9+9*s
        for acc,ang,S in((h,hr*30,rd(HA) if ridge else HA),(mi,hr*360,rd(MA) if ridge else MA)):
            m=np.zeros((H,W),np.uint8);hand(m,ang%360,*S,off);acc[R]+=m[R]/(255.*n)
    return h,mi
DUR,FPS,T0,T1=8.,30,.5,6.2
def day(t):
    x=np.clip((t-T0)/(T1-T0),0,1);a=.12;return float(x*x/(2*a*(1-a)) if x<a else (x-a/2)/(1-a) if x<1-a else 1-(1-x)**2/(2*a*(1-a)))
def frame(t):
    p,q=day(t-.25/FPS),day(t+.25/FPS);m=(p+q)/2;L,sun,amb=light(m);lx,ly,lz=L
    ws,ts=shadows(L);rimH=62.;sx,sy=-lx/lz*rimH,ly/lz*rimH
    litf=f32(poly([(x+sx,y+sy) for x,y in LIP],bl=2.2)/255.)
    N=lambda n:max(0.,float(np.dot(np.array(n)/np.linalg.norm(n),L)))
    c=.6   # clock normals: left/right/bottom recess walls
    clk=lz*(1-lip)+flo*litf*lz+bL*N((.78,-.45,.75))*.95+bR*N((-.78,-.45,.75))*.95+bB*N((0,.9,.6))
    vis=(wall*(1-ws)*lz+top*(1-ts)*max(ly,.0)*1.05+front*lz*.9)*(1-cm)+clk*cm
    # hand shadows on the face
    if 1:
        o=(-lx/lz*34,ly/lz*34);h,mi=layer(p,q,o);hs=cv2.GaussianBlur(np.maximum(h,mi),(0,0),2.2);vis=vis*(1-hs*flo*.92*cm)
    I=lin*(.50*amb[None,None]+1.02*sun[None,None]*vis[:,:,None]).astype(np.float32)
    h,mi=layer(p,q,(0,0));h2,mi2=[cv2.GaussianBlur(v,(0,0),1.6) for v in layer(p,q,(-3,-2),True)]
    for a,rg,ang,g in((h,h2,(9+9*m)*30,1.),(mi,mi2,(9+9*m)*360,1.1)):
        sp=.55+.75*abs(np.sin(np.deg2rad(ang)-np.arctan2(lx,ly))) if abs(q-p)<1e-5 or g==1. else .95
        I=I*(1-a[:,:,None])+a[:,:,None]*brass*f32(.45*amb+.85*sun*sp*lz*1.5)*g*(1+1.5*np.minimum(rg,a))[:,:,None]
    I=I*(1-hub[:,:,None])+hub[:,:,None]*lin*f32(.55*amb+.8*sun*lz)
    I=I*(1-ta)+tc*ta;I=np.where(I>.8,.8+.2*np.tanh((I-.8)/.2),I)
    return np.clip(255*np.clip(I,0,1)**(1/2.2)+.5,0,255).astype(np.uint8)
if __name__=='__main__':
    if 't' in sys.argv:
        cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([frame(t) for t in(0,2,3.35,4.8,7)]),None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA));sys.exit()
    D=G_+'meta-creatives/2027-01-launch/04-concrete-clock/';os.makedirs(D,exist_ok=True)
    V=[(a,b,subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x{b-a} -r {FPS} -i - -c:v libx264 -crf 15 -preset veryfast -pix_fmt yuv420p -an -movflags +faststart {D}g53-concrete-clock-grey-{n}.mp4'.split(),stdin=subprocess.PIPE)) for n,a,b in(('story-9x16',0,1920),('feed-4x5',270,1620))]
    last=None
    for i in range(int(DUR*FPS)):
        t=i/FPS;x=last if (last is not None and t>T1+.1) else cv2.cvtColor(frame(t),cv2.COLOR_BGR2RGB)
        if t>T1+.05:last=x
        for a,b,p in V:p.stdin.write(x[a:b].tobytes())
    for a,b,p in V:p.stdin.close();p.wait()
    e=frame(7.);[cv2.imwrite(D+f'g53-concrete-clock-grey-static-{n}.jpg',e[a:b],[1,94]) for n,a,b in(('story-9x16',0,1920),('feed-4x5',270,1620))]
