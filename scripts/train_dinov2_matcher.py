"""Train a residual matching head on frozen DINOv2 features using InsDet pairs."""
import csv,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image,ImageOps
from transformers import AutoModel,AutoImageProcessor
from sklearn.metrics import precision_recall_curve,accuracy_score,precision_score,recall_score,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
out=root/'results/dinov2_insdet_head_v1';out.mkdir(parents=True,exist_ok=True)
random.seed(663);np.random.seed(663);torch.manual_seed(663);torch.set_num_threads(8)
device='cuda'; assert torch.cuda.is_available()
splits={}
for split in ['train','validation','test']:
 with (root/f'data/processed/pairs_insdet_cutpaste_{split}.csv').open() as f:splits[split]=list(csv.DictReader(f))
sets={s:{r[k] for r in rows for k in ['left','right']} for s,rows in splits.items()}
for a,b in [('train','validation'),('train','test'),('validation','test')]:
 assert not sets[a]&sets[b],f'Image path overlap: {a}/{b}'
paths=sorted(set.union(*sets.values()));lookup={p:i for i,p in enumerate(paths)}
print(f'GPU: {torch.cuda.get_device_name(0)}; unique images: {len(paths)}; pairs: '+str({s:len(r) for s,r in splits.items()}),flush=True)
cache=out/'features.pt'
if cache.exists():
 saved=torch.load(cache,weights_only=False);assert saved['paths']==paths;features=saved['features']
else:
 processor=AutoImageProcessor.from_pretrained('facebook/dinov2-small')
 backbone=AutoModel.from_pretrained('facebook/dinov2-small').to(device).eval()
 chunks=[]
 with torch.inference_mode():
  for start in range(0,len(paths),48):
   images=[]
   for p in paths[start:start+48]:
    with Image.open(p) as image:images.append(ImageOps.exif_transpose(image).convert('RGB'))
   inputs=processor(images=images,return_tensors='pt').to(device)
   with torch.autocast('cuda',dtype=torch.float16):f=backbone(**inputs).last_hidden_state[:,0]
   chunks.append(nn.functional.normalize(f.float(),dim=-1).cpu())
   if start%480==0:print(f'Features {start}/{len(paths)}',flush=True)
 features=torch.cat(chunks);torch.save({'paths':paths,'features':features},cache)
 del backbone,processor;torch.cuda.empty_cache()
features=features.to(device)
data={s:(torch.tensor([[lookup[r['left']],lookup[r['right']]] for r in rows],device=device),torch.tensor([int(r['label']) for r in rows],device=device,dtype=torch.float)) for s,rows in splits.items()}
class Head(nn.Module):
 def __init__(self):
  super().__init__();self.projection=nn.Linear(384,384,bias=False);nn.init.zeros_(self.projection.weight)
  self.logit_scale=nn.Parameter(torch.tensor(2.9957));self.bias=nn.Parameter(torch.tensor(-10.))
 def encode(self,x):return nn.functional.normalize(x+self.projection(x),dim=-1)
 def forward(self,x,y):return (self.encode(x)*self.encode(y)).sum(-1)
model=Head().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=0.0003,weight_decay=0.01)
def threshold(y,s):
 p,r,t=precision_recall_curve(y,s);f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-10);return float(t[np.argmax(f)])
def metrics(y,s,t):
 pred=s>=t;return {'threshold':t,'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'examples':len(y)}
def evaluate(split,baseline=False):
 indices,labels=data[split]
 with torch.no_grad():
  a,b=features[indices[:,0]],features[indices[:,1]]
  scores=(a*b).sum(-1) if baseline else model(a,b)
 return labels.cpu().numpy(),scores.cpu().numpy()
y,s=evaluate('validation',True);bt=threshold(y,s)
baseline={'validation':metrics(y,s,bt)};y,s=evaluate('test',True);baseline['test']=metrics(y,s,bt)
history=[];best=-1
for epoch in range(1,16):
 model.train();indices,labels=data['train'];order=torch.randperm(len(labels),device=device);loss_sum=0
 for start in range(0,len(order),256):
  k=order[start:start+256];a,b=indices[k].unbind(1);score=model(features[a],features[b]);logits=model.logit_scale.exp().clamp(max=100)*score+model.bias
  loss=nn.functional.binary_cross_entropy_with_logits(logits,labels[k]);optimizer.zero_grad();loss.backward();optimizer.step();loss_sum+=float(loss)*len(k)
 model.eval();y,s=evaluate('validation');t=threshold(y,s);m=metrics(y,s,t)
 row={'epoch':epoch,'train_loss':loss_sum/len(labels),'validation_f1':m['f1'],'validation_threshold':t};history.append(row);print(json.dumps(row),flush=True)
 if m['f1']>best:
  best=m['f1'];torch.save({'head':model.state_dict(),'threshold':t,'backbone':'facebook/dinov2-small','training':'Frozen backbone; student-trained residual linear matching head','epoch':epoch},out/'best.pt')
 (out/'progress.json').write_text(json.dumps(history,indent=2))
checkpoint=torch.load(out/'best.pt',weights_only=False);model.load_state_dict(checkpoint['head']);model.eval();t=checkpoint['threshold']
trained={}
for split in ['validation','test']:
 y,s=evaluate(split);trained[split]=metrics(y,s,t)
summary={'backbone':'facebook/dinov2-small','training_scope':'Residual linear matching head and score calibration; backbone frozen','seed':663,'split_policy':'Existing InsDet profile-view splits; scene crops held out in test; synthetic cut-paste only in train; no Drive photos used','image_path_overlap':0,'pairs':{s:len(r) for s,r in splits.items()},'baseline':baseline,'fine_tuned':trained,'best_epoch':checkpoint['epoch'],'history':history}
(out/'metrics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].plot([h['epoch'] for h in history],[h['train_loss'] for h in history]);axes[0].set(title='Training loss',xlabel='Epoch',ylabel='BCE loss');axes[1].plot([h['epoch'] for h in history],[h['validation_f1'] for h in history]);axes[1].set(title='Validation F1',xlabel='Epoch',ylabel='F1');fig.tight_layout();fig.savefig(out/'curves.png');plt.close(fig)
