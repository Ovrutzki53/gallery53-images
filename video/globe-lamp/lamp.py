import cv2,numpy as np,subprocess,os,sys,wave
from PIL import Image,ImageDraw,ImageFont
z=np.load('/home/claude/lamp.npz');a,b=z['a'],z['b'];b=cv2.warpAffine(b,np.float32([[1,0,0],[0,1,1.2]]),(1080,1920),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
# local alignment check on lighting-independent edges (legs, table edge)
def hp(x):
    g=cv2.cvtColor(np.clip(x,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32);e=cv2.magnitude(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1));return e/(cv2.GaussianBlur(e,(0,0),15)+4)
ea,eb=hp(a),hp(b);S=[]
for x,y,w,h in((230,1100,120,290),(590,1100,130,330),(720,1120,160,320),(60,1540,500,150),(560,1540,460,150),(200,640,700,560)):
    (dx,dy),r=cv2.phaseCorrelate(ea[y:y+h,x:x+w].copy(),eb[y:y+h,x:x+w].copy(),cv2.createHanningWindow((w,h),5));S.append((round(dx,2),round(dy,2),round(r,2)))
print(S)
lin=lambda x:(np.clip(x,0,255)/255.)**2.2
enc=lambda x:255*np.clip(x,0,None)**(1/2.2)
rr=lambda p,q:np.median(b[p:q],(0,1))/np.median(a[p:q],(0,1));kf=rr(1720,1880);ke=rr(1600,1640);print('front ratios',kf,ke)
yy=np.arange(1920.);K=np.stack([np.interp(yy,[0,1575,1600,1650,1675,1919],[.66,.66,ke[c],ke[c],kf[c],kf[c]]) for c in range(3)],1).astype(np.float32)[:,None,:]
A=lin(a*K);Bl=lin(b);amb=np.minimum(A,Bl);L=Bl-A          # signed: keeps the generated warm frame exact
def tone(g):                                               # g = B,G,R multipliers of lamp light only
    P=np.maximum(L,0)*np.float32(g)+np.minimum(L,0)
    o=A+P; m=np.maximum(o.max(2,keepdims=True),1.);return np.clip(o/m,0,1)   # keep hue when bright
def F(p,s): return ImageFont.truetype(p,s,layout_engine=ImageFont.Layout.RAQM)
im=Image.new('RGBA',(1080,1920),(0,0,0,0));d=ImageDraw.Draw(im);c='#F3E9DA'
d.text((980,372),'מנורת כדור מזכוכית',font=F('Bell.ttf',76),fill=c,anchor='ra',direction='rtl')
d.text((980,462),'שלושה גווני אור',font=F('Bell.ttf',46),fill=c,anchor='ra',direction='rtl')
d.text((100,392),'GALLERY 53',font=F('Marc.ttf',36),fill=c,anchor='la')
O=np.array(im);oa=O[:,:,3:]/255.;oc=O[:,:,2::-1].astype(np.float32)
ST={'off':A,'warm':tone((1,1,1)),'neutral':tone((1.33,1.02,.95)),'cool':tone((1.72,1.05,.88))}
SEQ=[(0,'off'),(.9,'warm'),(3.1,'neutral'),(4.5,'cool'),(5.9,'warm')];DUR=8.;FPS=30
sm=lambda x:0 if x<=0 else 1 if x>=1 else x*x*(3-2*x)
cache={}
def frame(t):
    i=max(j for j,s in enumerate(SEQ) if t>=s[0]-1e-6);d=.16 if i==1 else .3
    p=sm((t-SEQ[i][0])/d) if i else 1.;key=(i,round(p,4))
    if key not in cache:
        x=ST[SEQ[i][1]] if p==1 else ST[SEQ[i-1][1]]*(1-p)+ST[SEQ[i][1]]*p
        cache.clear();cache[key]=np.clip(enc(x)*(1-oa)+oc*oa,0,255).astype(np.uint8)
    return cache[key]
if 't' in sys.argv:
    cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.hstack([frame(t) for t in(0,2,4,5.5,7.5)]),None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA));sys.exit()
P=[(c,subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 1080x{c[1]-c[0]} -r {FPS} -i - -c:v libx264 -crf 15 -preset veryfast -pix_fmt yuv420p -movflags +faststart /home/claude/l_{n}.mp4'.split(),stdin=subprocess.PIPE)) for n,c in(('story',(0,1920)),('feed',(330,1680)))]
for i in range(int(DUR*FPS)):
    f=frame(i/FPS)
    for c,p in P:p.stdin.write(f[c[0]:c[1]].tobytes())
for c,p in P:p.stdin.close();p.wait()
sr=48000;n=int(DUR*sr);W=np.zeros(n);rng=np.random.default_rng(7)
def hit(t,g,f0,dec):
    m=int(.08*sr);x=np.arange(m)/sr;y=(.6*np.sin(2*np.pi*f0*x)*np.exp(-x*dec)+.3*np.sin(2*np.pi*f0*2.6*x)*np.exp(-x*dec*1.7)+.4*rng.standard_normal(m)*np.exp(-x*1100))*np.minimum(1,x/.0005);i=int(t*sr);W[i:i+m]+=g*y
for j,(t,_) in enumerate(SEQ[1:]): hit(t-.02,1. if j==0 else .7,1500,150);hit(t+.045,.45,1050,170)   # switch: press and release
W=cv2.GaussianBlur(W.reshape(1,-1),(0,0),1.1).ravel();W*=.3/np.abs(W).max()
w=wave.open('/home/claude/lamp.wav','wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes((W*32767).astype(np.int16).tobytes());w.close()
D='/home/claude/gallery53-images/meta-creatives/2027-01-launch/02-globe-lamp/';os.makedirs(D,exist_ok=True)
for n_,q in(('story','story-9x16'),('feed','feed-4x5')): subprocess.run(['ffmpeg','-y','-loglevel','error','-i',f'/home/claude/l_{n_}.mp4','-i','/home/claude/lamp.wav','-c:v','copy','-c:a','aac','-b:a','160k','-ac','2','-movflags','+faststart',D+f'g53-globe-lamp-orange-{q}.mp4'],check=True)
