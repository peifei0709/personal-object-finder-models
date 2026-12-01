"""GPU inference: pretrained SAM proposals and the trained DINOv2 matching head."""
import base64,io,threading,os,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from transformers import pipeline,AutoModel,AutoImageProcessor
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from object_finder_models.dinov2_head import load_matching_head
app=FastAPI()
lock=threading.Lock()
sam=None;model=None;processor=None
head=None;threshold=None;provenance={}
variant=os.environ.get('DINO_MODEL_VARIANT','tuned')
if variant not in ('base','tuned'):raise ValueError('DINO_MODEL_VARIANT must be base or tuned')
model_name='SAM + pretrained DINOv2' if variant=='base' else 'SAM + trained DINOv2 head'
class Request(BaseModel):
    object:dict
    imageUri:str
def decode(uri):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(uri.split(',',1)[1])))).convert('RGB')
@app.on_event('startup')
def load():
    global sam,model,processor,head,threshold,provenance
    torch.set_num_threads(8)
    assert torch.cuda.is_available(),'CUDA required for this trial'
    sam=pipeline('mask-generation',model='facebook/sam-vit-base',device=0)
    processor=AutoImageProcessor.from_pretrained('facebook/dinov2-small')
    model=AutoModel.from_pretrained('facebook/dinov2-small').cuda().eval()
    if variant=='tuned':
        head,threshold,provenance=load_matching_head(os.environ.get('DINO_HEAD_CHECKPOINT',str(root/'results/dinov2_insdet_head_v1/best.pt')),'cuda')
    else:
        threshold=float(os.environ.get('DINO_BASE_THRESHOLD','.5'))
        provenance={'backbone':'facebook/dinov2-small','trainingScope':'pretrained baseline; no matching head','threshold':threshold}
    print({'model':model_name,**provenance},flush=True)
@app.get('/health')
def health():return {'status':'ok' if model is not None and (variant=='base' or head is not None) else 'loading','model':model_name,**provenance}
def encode(images):
    outputs=[]
    with torch.inference_mode():
        for i in range(0,len(images),16):
            inputs=processor(images=images[i:i+16],return_tensors='pt').to('cuda')
            f=model(**inputs).last_hidden_state[:,0]
            outputs.append(torch.nn.functional.normalize(f,dim=-1))
    return torch.cat(outputs)
@app.post('/infer')
def infer(req:Request):
    with lock:
        refs=req.object.get('referenceImageUris',[])
        if not refs:return {'status':'no_candidate','message':'Register reference photos first.'}
        frame=decode(req.imageUri);original=frame.size;frame.thumbnail((768,768))
        masks=sam(frame,points_per_side=8,points_per_batch=8,pred_iou_thresh=.8,stability_score_thresh=.9)['masks']
        crops=[];boxes=[]
        for mask in masks:
            mask=np.asarray(mask).astype(bool);ys,xs=np.where(mask)
            if len(xs)<80:continue
            b=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]
            if (b[2]-b[0])*(b[3]-b[1])>frame.width*frame.height*.6:continue
            foreground=Image.new('RGB',frame.size,'white');foreground.paste(frame,mask=Image.fromarray(mask.astype('uint8')*255));crop=foreground.crop(b)
            side=max(crop.size);square=Image.new('RGB',(side,side),'white');square.paste(crop,((side-crop.width)//2,(side-crop.height)//2));crops.append(square);boxes.append(b)
        if not crops:return {'status':'no_candidate','message':'No object candidates found.'}
        with torch.inference_mode():
            crop_features=encode(crops);ref_features=encode([decode(r) for r in refs])
            baseline_scores=(crop_features@ref_features.T).max(dim=1).values
            scores=baseline_scores if variant=='base' else (head.encode(crop_features)@head.encode(ref_features).T).max(dim=1).values
        order=scores.argsort(descending=True);index=int(order[0]);score=float(scores[index]);b=boxes[index]
        box=[b[0]*original[0]/frame.width,b[1]*original[1]/frame.height,b[2]*original[0]/frame.width,b[3]*original[1]/frame.height]
        def original_box(b):return [b[0]*original[0]/frame.width,b[1]*original[1]/frame.height,b[2]*original[0]/frame.width,b[3]*original[1]/frame.height]
        baseline_index=int(baseline_scores.argmax())
        return {'status':'matched' if score>=threshold else 'uncertain','confidence':score,'box':box,'message':'Candidate selected for Gemini verification.','model':'sam_dinov2_pretrained_trial' if variant=='base' else 'sam_dinov2_trained_head','candidateCount':len(boxes),'candidateBoxes':[original_box(b) for b in boxes],'topCandidates':[{'box':original_box(boxes[int(i)]),'score':float(scores[int(i)])} for i in order[:5]],'baseline':{'box':original_box(boxes[baseline_index]),'score':float(baseline_scores[baseline_index])},**provenance}
