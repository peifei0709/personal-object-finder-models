"""Short-lived local CSRT tracking sessions for the Android camera trial."""
import base64,io,time,uuid,threading
import cv2
import numpy as np
from PIL import Image,ImageOps
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
app=FastAPI();sessions={};lock=threading.Lock()
class Frame(BaseModel):
    imageUri:str
    currentImageUri:str|None=None
    box:list[float]|None=None
    sessionId:str|None=None
def decode(uri):
    image=ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(uri.split(',',1)[1])))).convert('RGB')
    image.thumbnail((640,640))
    return cv2.cvtColor(np.array(image),cv2.COLOR_RGB2BGR)
@app.get('/health')
def health():return {'status':'ok','tracker':'CSRT','mode':'sampled frames'}
@app.post('/track/start')
def start(req:Frame):
    if not req.box or len(req.box)!=4:raise HTTPException(400,'A verified normalized box is required')
    x,y,X,Y=req.box
    if not 0<=x<X<=1 or not 0<=y<Y<=1:raise HTTPException(400,'Invalid normalized box')
    frame=decode(req.imageUri);h,w=frame.shape[:2]
    box=(int(x*w),int(y*h),max(2,int((X-x)*w)),max(2,int((Y-y)*h)))
    acquisition_score=1.0
    if req.currentImageUri:
        current=decode(req.currentImageUri)
        template=cv2.cvtColor(frame[box[1]:box[1]+box[3],box[0]:box[0]+box[2]],cv2.COLOR_BGR2GRAY)
        gray=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
        if template.size<64 or template.std()<8:return {'status':'lost','reason':'Insufficient target texture'}
        candidates=[]
        for scale in [.75,.9,1.,1.1,1.25]:
            tw,th=int(template.shape[1]*scale),int(template.shape[0]*scale)
            if min(tw,th)<8 or tw>=gray.shape[1] or th>=gray.shape[0]:continue
            response=cv2.matchTemplate(gray,cv2.resize(template,(tw,th)),cv2.TM_CCOEFF_NORMED)
            _,score,_,location=cv2.minMaxLoc(response)
            candidates.append((score,location[0],location[1],tw,th))
        if not candidates:return {'status':'lost','reason':'No current-frame match'}
        best=max(candidates);acquisition_score=float(best[0]);box=tuple(int(v) for v in best[1:])
        if acquisition_score<.80:return {'status':'lost','reason':'Current-frame match is uncertain','score':acquisition_score}
        frame=current;h,w=frame.shape[:2]
    tracker=cv2.TrackerCSRT_create();tracker.init(frame,box)
    now=time.monotonic();sid=str(uuid.uuid4())
    with lock:
        for key in list(sessions):
            if now-sessions[key]['time']>60:del sessions[key]
        if len(sessions)>=8:raise HTTPException(429,'Too many tracking sessions')
        area=box[2]*box[3]/(w*h)
        sessions[sid]={'tracker':tracker,'time':now,'shape':frame.shape,'initial':area,'area':area,'count':0}
    return {'sessionId':sid,'status':'tracking','acquisitionScore':acquisition_score}
@app.post('/track/update')
def update(req:Frame):
    started=time.perf_counter()
    frame=decode(req.imageUri)
    with lock:
        s=sessions.get(req.sessionId)
        if not s or time.monotonic()-s['time']>60:
            sessions.pop(req.sessionId,None);return {'status':'lost'}
        s['time']=time.monotonic()
        if frame.shape!=s['shape']:sessions.pop(req.sessionId,None);return {'status':'lost'}
        ok,b=s['tracker'].update(frame);h,w=frame.shape[:2];x,y,bw,bh=b
        if not ok or bw<2 or bh<2 or x<0 or y<0 or x+bw>w or y+bh>h:
            sessions.pop(req.sessionId,None);return {'status':'lost'}
        area=bw*bh/(w*h);s['area']=.75*s['area']+.25*area;s['count']+=1
        ratio=s['area']/s['initial']
        trend='possibly_closer' if s['count']>=6 and ratio>1.35 else 'possibly_farther' if s['count']>=6 and ratio<.70 else 'steady'
        return {'status':'tracking','box':[x/w,y/h,(x+bw)/w,(y+bh)/h],'trend':trend,'areaRatio':ratio,'processingMs':round((time.perf_counter()-started)*1000,2)}
@app.post('/track/stop')
def stop(req:Frame):
    with lock:sessions.pop(req.sessionId,None)
    return {'status':'stopped'}
