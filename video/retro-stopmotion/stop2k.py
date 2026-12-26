import cv2,numpy as np,subprocess,sys
from PIL import Image,ImageDraw,ImageFont
z=np.load('/home/claude/st2k.npz');U=1080/768
def clean(p):
    p=np.clip(p,0,255).astype(np.uint8)
    X=[round(v*U) for v in(540,900,300,520)];box=(slice(X[0],X[1]),slice(X[2],X[3]))
    q=cv2.resize(p[box],(1100,1800),interpolation=cv2.INTER_CUBIC).astype(np.float32);src=q.copy()
    for xl,xr,ya,yb,sl in((285,695,112,228,-.06),(290,800,694,1078,-.084),(400,800,1545,1652,-.09)):
        n=xr-xl;t=np.linspace(0,1,n)[:,None]
        xs=np.arange(xl,xr);off=(xs-xl)*sl;w=18
        sm=cv2.blur(src,(1,9))
        for y in range(ya,yb):
            L=sm[y,xl-w:xl].mean(0);R=sm[int(round(y+n*sl)),xr:xr+w].mean(0);ln=L*(1-t)+R*t
            e=min(1,(y-ya)/5,(yb-1-y)/5);yy=np.round(y+off).astype(int)
            q[yy,xs]=q[yy,xs]*(1-e)+ln*e
            q[np.minimum(yy+1,q.shape[0]-1),xs]=q[yy,xs]
    hh,ww=X[1]-X[0],X[3]-X[2]
    ch=cv2.resize((np.abs(q-src).max(2)>0).astype(np.float32),(ww,hh),interpolation=cv2.INTER_AREA)[:,:,None]
    out=p.astype(np.float32);out[box]=out[box]*(1-ch)+cv2.resize(q,(ww,hh),interpolation=cv2.INTER_AREA)*ch
    return np.clip(out,0,255).astype(np.uint8)
def up(p): 
    q=p[8:1928];return cv2.addWeighted(q,1.12,cv2.GaussianBlur(q,(0,0),1.0),-.12,0)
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

    import wave
    sr=48000;n=int(DUR*sr);A=np.zeros(n);rng=np.random.default_rng(53)
    def hit(t,g,f0,dec):
        L=int(.09*sr);x=np.arange(L)/sr
        y=.55*np.sin(2*np.pi*f0*x)*np.exp(-x*dec)+.3*np.sin(2*np.pi*f0*2.37*x)*np.exp(-x*dec*1.6)+.35*rng.standard_normal(L)*np.exp(-x*900)
        y*=np.minimum(1,x/.0006);i=int(t*sr);A[i:i+L]+=g*y[:max(0,n-i)]
    from numpy import interp
    for k,nt in(('wd',3),('dt',3),('mo',4)):
        t0,d=ROLL[k][2:];tt=np.linspace(0,1,400);pp=[ease(v) for v in tt]
        for j in range(nt): hit(t0+d*interp((j+.5)/(nt+.5),pp,tt),.10+.02*j,2300+60*j,190)   # wheel detents follow the roll
        hit(t0+d*interp(.985,pp,tt),.30,1350,120)                                          # card settles
    A=cv2.GaussianBlur(A.reshape(1,-1),(0,0),1.1).ravel();A*=.35/np.abs(A).max()
    w=wave.open('/home/claude/click.wav','wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes((A*32767).astype(np.int16).tobytes());w.close()
    import os
    for n_ in('story','feed'):
        v=f'/home/claude/gallery53-retro-stopmotion-{n_}.mp4'
        subprocess.run(['ffmpeg','-y','-loglevel','error','-i',v,'-i','/home/claude/click.wav','-c:v','copy','-c:a','aac','-b:a','160k','-ac','2','-movflags','+faststart',v+'.t.mp4'],check=True);os.replace(v+'.t.mp4',v)
