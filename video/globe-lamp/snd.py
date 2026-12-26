import numpy as np,wave,subprocess
sr=48000;D=8.;n=int(sr*D);T=np.arange(n)/sr;ts=[.9,3.1,4.5,5.9]
def tok(W,t,g,f):
    m=int(.16*sr);x=np.arange(m)/sr;y=(np.sin(2*np.pi*(f*x+18*(1-np.exp(-x*60))/60))*np.exp(-x*42)+.22*np.sin(2*np.pi*f*2.7*x)*np.exp(-x*90))*np.minimum(1,x/.0015);i=int(t*sr);W[i:i+m]+=g*y
def low(x,fc):
    X=np.fft.rfft(x);f=np.fft.rfftfreq(len(x),1/sr);return np.fft.irfft(X/(1+(f/fc)**4),len(x))
def out(name,W,pk):
    W=W*np.minimum(1,(D-T)/.6)[:,None] if W.ndim==2 else np.stack([W*np.minimum(1,(D-T)/.6)]*2,1)
    W=W*pk/np.abs(W).max();w=wave.open(name+'.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes((W*32767).astype('<i2').tobytes());w.close()
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i','g53-globe-lamp-orange-story-9x16.mp4','-i',name+'.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',f'g53-globe-lamp-sound-{name}.mp4'],check=True)
# soft: deep, rounded wooden tok
W=np.zeros(n)
for i,t in enumerate(ts): tok(W,t-.01,1 if i==0 else .6,310 if i==0 else 360)
out('soft',low(W,2200),.4)
# warm: soft tok + pad that swells with the light, chord shifts slightly per tone
S=np.zeros((n,2));ch=[(146.8,220,293.7,370),(146.8,220,329.6,370),(164.8,246.9,329.6,415.3),(146.8,220,293.7,370)]
for i,c in enumerate(ch):
    a,b=ts[i],(ts[i+1] if i<3 else D);env=np.clip((T-a)/(1.1 if i==0 else .7),0,1)*np.clip((b+.7-T)/.7,0,1);env=env*env*(3-2*env)
    for k,f in enumerate(c):
        for s,det in((0,-.35),(1,.35)):
            S[:,s]+=env*(.9**k)*(np.sin(2*np.pi*(f+det)*T+k)+.25*np.sin(2*np.pi*2*(f+det)*T+k*2)*(.7+.3*np.sin(2*np.pi*.3*T+k)))
S=np.stack([low(S[:,j],1400) for j in(0,1)],1);S/=np.abs(S).max()
out('warm',S*.55+np.stack([low(W,2200)]*2,1)/np.abs(W).max()*.8,.42)
