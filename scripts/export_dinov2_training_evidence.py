"""Export saved-run evidence without retraining or changing evaluation thresholds."""
import csv,json,platform
from pathlib import Path
import torch
from PIL import Image,ImageDraw,ImageOps
from torch.utils.tensorboard import SummaryWriter
root=Path(__file__).resolve().parents[1];out=root/'results/dinov2_insdet_head_v1'
metrics=json.loads((out/'metrics.json').read_text());checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
cached=torch.load(out/'features.pt',map_location='cpu',weights_only=False);features=cached['features'];lookup={p:i for i,p in enumerate(cached['paths'])}
writer=SummaryWriter(str(out/'tensorboard'))
for row in metrics['history']:
 for key in ['train_loss','validation_f1','validation_threshold']:writer.add_scalar(key,row[key],row['epoch'])
writer.add_text('provenance','Scalars exported after training from saved progress.json. No per-batch timing was recorded.');writer.close()
with (out/'history.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=metrics['history'][0].keys());w.writeheader();w.writerows(metrics['history'])
config={'command':'python scripts/train_dinov2_matcher.py','seed':663,'epochs':15,'batch_size':256,'optimizer':'AdamW','learning_rate':.0003,'weight_decay':.01,'backbone':'facebook/dinov2-small','backbone_frozen':True,'head':'384x384 residual linear projection, L2 normalization','loss':'Binary cross entropy with learned cosine scale and bias','selection':'Best validation F1; threshold selected using validation only','test_used_for_selection':False,'drive_used_for_training':False,'environment':{'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)},'limitations':['TensorBoard events reconstructed from saved epoch history.','Validation uses different views of the same object identities, not unseen identities.','Exact image paths are disjoint; near-duplicate content was not audited.','Validation consists of profile images; test includes scene crops, causing a domain gap.','Pair metrics are not full-scene detection or mobile task success.','SAM masks and white-background crops differ from the InsDet head training images.','Backbone was frozen; this is matching-head training, not backbone fine-tuning.']}
(out/'config.json').write_text(json.dumps(config,indent=2))
with (root/'data/processed/pairs_insdet_cutpaste_test.csv').open() as f:pairs=list(csv.DictReader(f))
state=checkpoint['head'];encoded=torch.nn.functional.normalize(features+features@state['projection.weight'].T,dim=-1)
records=[]
for row in pairs:
 a,b=lookup[row['left']],lookup[row['right']];score=float((encoded[a]*encoded[b]).sum());baseline=float((features[a]*features[b]).sum());pred=int(score>=checkpoint['threshold'])
 records.append({**row,'baseline_score':baseline,'tuned_score':score,'tuned_prediction':pred,'correct':pred==int(row['label'])})
with (out/'test_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
for correct,label in [(True,'success'),(False,'failure')]:
 selected=[r for r in records if r['correct']==correct][:10]
 sheet=Image.new('RGB',(1000,1100),'white');d=ImageDraw.Draw(sheet)
 for i,r in enumerate(selected):
  x=(i%2)*500;y=(i//2)*220;d.text((x+5,y+4),f"label={r['label']} pred={r['tuned_prediction']} score={r['tuned_score']:.3f}",fill='black')
  for k,key in enumerate(['left','right']):
   with Image.open(r[key]) as im:im=ImageOps.contain(im.convert('RGB'),(230,185));sheet.paste(im,(x+5+k*245,y+30))
 sheet.save(out/f'{label}-examples.jpg')
print('Exported TensorBoard events, configuration, history, all test predictions and example sheets.')
