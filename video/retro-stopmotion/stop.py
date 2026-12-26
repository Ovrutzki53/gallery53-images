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
        if t is not None: d.text((800,800+o*H*4*1.15),t,font=f,fill=238,anchor='ms')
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
# (until, hand, wd, dt, mo) each = (from,to,p)
S,M_,d31,d1,J,Fe=[(x,x,0) for x in('Sunday','Monday','31','1','January','February')]
T=[(.45,'-',S,d31,J),(.95,'a',S,d31,J),(1.12,'a',('Sunday','Monday',.5),d31,J),(1.75,'a',M_,d31,J),(1.95,'-',M_,d31,J),
(2.45,'b',M_,d31,J),(2.62,'b',M_,('31','1',.5),J),(3.25,'b',M_,d1,J),(3.45,'-',M_,d1,J),
(4.05,'c',M_,d1,J),(4.25,'c',M_,d1,('January','February',.33)),(4.45,'c',M_,d1,('January','February',.68)),(5.2,'c',M_,d1,Fe),(7.0,'-',M_,d1,Fe)]
def frame(s):
    _,h,w,d,m=s;f=B[h].astype(np.float32)
    for k,(a,b,p) in(('wd',w),('dt',d),('mo',m)):
        i=ink(k,a,b if p else None,p);f=f*(1-i)+np.float32([26,24,26])*i
    return (f*(1-oa)+oc*oa).astype(np.uint8)
FR=[frame(s) for s in T]
cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([FR[i] for i in(0,2,3,6,11,13)]),None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA))
cv2.imwrite('/home/claude/y.png',FR[-1][330:1680])
cv2.imwrite('/home/claude/v.png',FR[-1][740:1300,380:760])
if len(sys.argv)<2:
  for name,cr in(('story',(0,1920)),('feed',(330,1680))):
    p=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 1080x{cr[1]-cr[0]} -r 30 -i - -c:v libx264 -crf 15 -preset veryfast -pix_fmt yuv420p -movflags +faststart /home/claude/gallery53-retro-stopmotion-{name}.mp4'.split(),stdin=subprocess.PIPE)
    for i in range(210):
        k=next(j for j,s in enumerate(T) if i/30<s[0]);p.stdin.write(FR[k][cr[0]:cr[1]].tobytes())
    p.stdin.close();p.wait()
