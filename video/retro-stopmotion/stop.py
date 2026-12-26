import cv2,numpy as np,subprocess,sys
from PIL import Image,ImageDraw,ImageFont
z=np.load('/home/claude/st.npz');U=1080/768
def clean(p):
    p=np.clip(p,0,255).astype(np.uint8)
    g=cv2.cvtColor(p,cv2.COLOR_BGR2GRAY);m=np.zeros_like(g)
    for x0,y0,x1,y1,t in((358,563,438,586,120),(358,675,458,751,190),(382,848,460,872,120)): m[y0:y1,x0:x1]=(g[y0:y1,x0:x1]<t)*255
    q=cv2.resize(p[540:900,300:520],None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC).astype(np.float32);src=q.copy()
    for xl,xr,ya,yb,sl in((285,695,112,228,-.06),(290,800,694,1078,-.084),(400,800,1545,1652,-.09)):
        n=xr-xl;t=np.linspace(0,1,n)[:,None]
        xs=np.arange(xl,xr);off=(xs-xl)*sl;w=18
        sm=cv2.blur(src,(1,9))
        for y in range(ya,yb):
            L=sm[y,xl-w:xl].mean(0);R=sm[int(round(y+n*sl)),xr:xr+w].mean(0);ln=L*(1-t)+R*t
            e=min(1,(y-ya)/5,(yb-1-y)/5);yy=np.round(y+off).astype(int)
            q[yy,xs]=q[yy,xs]*(1-e)+ln*e
            q[np.minimum(yy+1,q.shape[0]-1),xs]=q[yy,xs]
    out=p.copy();out[540:900,300:520]=np.clip(cv2.resize(q,(220,360),interpolation=cv2.INTER_AREA),0,255)
    return out
def up(p):
    q=cv2.resize(p,(1080,1935),interpolation=cv2.INTER_LANCZOS4)[8:1928]
    return cv2.addWeighted(q,1.35,cv2.GaussianBlur(q,(0,0),1.6),-.35,0)
B={k:up(clean(z[n])) for k,n in(('-','plate'),('a','a'),('b','b'),('c','c'))}
def F(p,s,w=None):
    f=ImageFont.truetype(p,s,layout_engine=ImageFont.Layout.RAQM)
    if w: f.set_variation_by_axes(w)
    return f
N=lambda x,y:((300+x/5)*U,(540+y/5)*U-8)
# key:(centre, right slope, down lean, font, mask polygon in 5x coords)
D={'wd':(N(490,198),-.06,0,F('jost.ttf',26*4,[680]),[(125,130),(885,80),(880,228),(170,276)],28),
 'dt':(N(552,1020),-.084,.13,F('notosans.ttf',124*4,[400,100]),[(170,690),(920,625),(985,1070),(222,1135)],92),
 'mo':(N(610,1616),-.09,0,F('jost.ttf',26*4,[680]),[(240,1565),(1010,1495),(1000,1635),(275,1700)],28)}
def ink(k,a,b,p):
    (cx,cy),sl,le,f,poly,H=D[k]
    L=Image.new('L',(1600,1600),0);d=ImageDraw.Draw(L)
    for t,o in((a,-p),(b,1-p)):
        if t is not None: d.text((800,800+o*H*4*1.5),t,font=f,fill=238,anchor='ms')
    M=np.float32([[.25,.25*le,0],[.25*sl,.25,0]]);M[0,2]=cx-(M[0,0]+M[0,1])*800;M[1,2]=cy-(M[1,0]+M[1,1])*800
    A=cv2.warpAffine(cv2.GaussianBlur(np.array(L),(0,0),1.8),M,(1080,1920),flags=cv2.INTER_AREA)
    m=np.zeros((1920,1080),np.uint8);cv2.fillPoly(m,[np.int32([N(*q) for q in poly])],255);m=cv2.GaussianBlur(m,(5,5),0)
    return (A.astype(np.uint16)*m//255).astype(np.float32)[:,:,None]/255
def lab():
    im=Image.new('RGBA',(1080,1920),(0,0,0,0));d=ImageDraw.Draw(im);c='#3A211A'
    d.text((980,372),'לוח שנה נצחי',font=F('Bell.ttf',76),fill=c,anchor='ra',direction='rtl')
    d.text((980,462),'מסובבים פעם ביום',font=F('Bell.ttf',46),fill=c,anchor='ra',direction='rtl')
    d.text((100,392),'GALLERY 53',font=F('Marc.ttf',36),fill=c,anchor='la')
    return np.array(im)
O=lab();oa=O[:,:,3:].astype(np.float32)/255;oc=O[:,:,2::-1].astype(np.float32)

B={k:(v.astype(np.float32)*(1-oa)+oc*oa) for k,v in B.items()}
FPS=30;DUR=8.0
HANDS=[(.45,'-'),(1.95,'a'),(2.1,'-'),(3.65,'b'),(3.8,'-'),(5.75,'c'),(DUR,'-')]
ROLL={'wd':('Sunday','Monday',.7,.85),'dt':('31','1',2.35,.95),'mo':('January','February',4.05,1.35)}
ease=lambda x:0. if x<=0 else 1. if x>=1 else x*x*x*(x*(6*x-15)+10)
cache={}
def inkc(k,t):
    a,b,t0,d=ROLL[k];p=ease((t-t0)/d)
    if p in(0.,1.):
        if (k,p) not in cache: cache[k,p]=ink(k,a if p==0 else b,None,0)
        return cache[k,p]
    # shutter: average 3 sub-frames for a natural film-like roll
    return sum(ink(k,a,b,ease((t+o/FPS/2-t0)/d)) for o in(-.5,0,.5))/3
def frame(t):
    h=next(n for u,n in HANDS if t<u);f=B[h].copy()
    for k in ROLL:
        i=inkc(k,t);y=slice(740,1300);x=slice(380,780);f[y,x]=f[y,x]*(1-i[y,x])+np.float32([26,24,26])*i[y,x]
    return np.clip(f,0,255).astype(np.uint8)
if 't' in sys.argv:
    cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([frame(t)[560:1560] for t in(0,1.12,2.8,4.6,4.9,7)]),None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA))
else:
    P=[(c,subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 1080x{c[1]-c[0]} -r {FPS} -i - -c:v libx264 -crf 15 -preset veryfast -pix_fmt yuv420p -movflags +faststart /home/claude/gallery53-retro-stopmotion-{n}.mp4'.split(),stdin=subprocess.PIPE)) for n,c in(('story',(0,1920)),('feed',(330,1680)))]
    last=None
    for i in range(int(DUR*FPS)):
        f=frame(i/FPS)
        for c,p in P: p.stdin.write(f[c[0]:c[1]].tobytes())
    for c,p in P: p.stdin.close();p.wait()
