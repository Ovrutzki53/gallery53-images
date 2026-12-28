import cv2,numpy as np,os,sys
G='/home/claude/gallery53-images/';P=G+'organic-posts/2027-01/';A=G+'meta-creatives/2027-01-launch/';os.makedirs(P,exist_ok=True)
sys.argv=['x'];Q=[cv2.IMWRITE_JPEG_QUALITY,94]
def load(path,notext=False,sub=()):
    s=open(path).read().split("if 't' in sys.argv:")[0]
    for a,b in sub: assert a in s,a;s=s.replace(a,b)
    if notext: s=s.replace("d.text((980","0 and d.text((980").replace("d.text((100","0 and d.text((100")
    n={};exec(compile(s,path,'exec'),n);return n
R=G+'out/'
def crop(p,cx,y0,w,out):          # 4:5 crop straight from the 2K source
    x=cv2.imread(R+p)
    if 'vases' in p:              # smooth faint vertical streaks in the table front
        b=cv2.GaussianBlur(x,(0,0),45).astype(np.float32);w_=np.clip((np.arange(len(x))-1880)/220.,0,1)[:,None,None];x=np.clip(x*(1-w_)+(b+np.random.default_rng(1).normal(0,1.2,(*x.shape[:2],1)))*w_,0,255).astype(np.uint8)
    h=round(w*1.25);x0=int(np.clip(cx-w/2,0,x.shape[1]-w));y0=min(y0,x.shape[0]-h)
    q=cv2.resize(x[y0:y0+h,x0:x0+w],(1080,1350),interpolation=cv2.INTER_AREA);cv2.imwrite(out,q,Q);return q
o=[]
# retro calendar: Friday 1 January (1.1.2027)
fri=[("'Sunday','Monday'","'Sunday','Friday'"),("'January','February'","'January','January'")]
o.append(load('/home/claude/repo/stop2k.py',True,fri)['frame'](7.)[380:1730]);m=np.zeros((1350,1080),np.uint8);m[426:434,597:607]=255;o[-1]=cv2.inpaint(o[-1],m,3,cv2.INPAINT_TELEA);cv2.imwrite(P+'01-retro-calendar.jpg',o[-1],Q)
o.append(crop('s07-lamp-on/scene-0.jpg',768,640,1420,P+'02-globe-lamp.jpg'))
o.append(crop('s08-vases-full/scene-0.jpg',768,545,1400,P+'03-acrylic-vases.jpg'))
# static ads, same layout as the videos
for path,t,y,n in(('stop2k.py',7.,330,'01-retro-calendar/g53-retro-calendar-red'),('lamp.py',2.,330,'02-globe-lamp/g53-globe-lamp-orange'),('vases.py',5.,258,'03-acrylic-vases/g53-acrylic-vases-set')):
    f=load('/home/claude/repo/'+path)['frame'](t);cv2.imwrite(A+n+'-static-story-9x16.jpg',f,Q);cv2.imwrite(A+n+'-static-feed-4x5.jpg',f[y:y+1350],Q);o.append(f[y:y+1350])
cv2.imwrite('/home/claude/x.jpg',cv2.resize(np.vstack([np.hstack(o[:3]),np.hstack(o[3:])]),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
