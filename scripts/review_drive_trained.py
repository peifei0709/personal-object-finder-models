"""Validate stored box geometry and make a contact sheet without new inference."""
from pathlib import Path
import json
from PIL import Image,ImageDraw
from compare_drive_trained import jpeg
import base64
root=Path(__file__).resolve().parents[1]/'results/drive-trained-comparison'
records=json.loads((root/'summary.json').read_text())
source=json.loads((root.parents[1]/'configs/drive_scene_manifest.json').read_text())
for row in source:
    for image in [row['scene'],*row['references']]:
        image['path']=str(root.parents[1]/image['path'])
sheet=Image.new('RGB',(1600,2400),'white');d=ImageDraw.Draw(sheet)
cols=['reference','dinov2','base','tuned']
for j,c in enumerate(cols):d.text((j*400+5,3),c,fill='black')
for i,r in enumerate(records):
    folder=root/f'{r["case"]:02d}'
    for n,ref in enumerate(source[r['case']-1]['references'],1):
        (folder/f'reference-{n}.jpg').write_bytes(base64.b64decode(jpeg(ref['path'])))
    if (folder/'scene.jpg').exists():
        im=Image.open(folder/'scene.jpg').convert('RGB');ImageDraw.Draw(im).rectangle(tuple(r['vision']['baseline']['box']),outline='#174ea6',width=3);im.save(folder/'pretrained.jpg',quality=90)
    for label in ['base','tuned']:
        result=r.get(label,{}).get('response',{});box=result.get('box_2d')
        valid=isinstance(box,list) and len(box)==4 and all(isinstance(x,(int,float)) and 0<=x<=1000 for x in box) and box[0]<box[2] and box[1]<box[3]
        r.get(label,{})['validBox']=valid
        if not (folder/f'{label}.jpg').exists() and (folder/'scene.jpg').exists():
            im=Image.open(folder/'scene.jpg');im.save(folder/f'{label}.jpg')
    if r.get('error','').startswith('x1 must be'):r['renderWarning']=r.pop('error')
    (folder/'result.json').write_text(json.dumps(r,indent=2))
    for j,c in enumerate(cols):
        p=folder/(c+'.jpg')
        if p.exists():
            im=Image.open(p);im.thumbnail((390,210));sheet.paste(im,(j*400+(390-im.width)//2,25+i*235))
        d.text((j*400+5,235+i*235),str(r['case'])+' '+r['scene'][:35],fill='black')
sheet.save(root/'review-contact.jpg')
(root/'summary.json').write_text(json.dumps(records,indent=2))
