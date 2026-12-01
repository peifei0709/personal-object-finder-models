import json
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

root=Path(__file__).resolve().parents[1]
source=root/'data/drive-full'
output=root/'results/sam-dinov2-drive-full'
output.mkdir(parents=True,exist_ok=True)
files=json.loads((source/'manifest.json').read_text())
def group(f):
    g=f['group'].lower()
    if 'arizona' in g or 'bottle on the floor' in g:return 'arizona'
    if 'skincare' in g:return 'skincare'
    if 'bouquet' in g:return 'bouquet'
    if 'victoria' in g:return 'victoria'
    if 'airpods' in g:return 'airpods'
    if 'candy' in g:return 'candy'
    if 'radio' in g:return 'radio'
    return g
refs={}
for f in files:
    if f['role']=='ref':refs.setdefault(group(f),[]).append(f)
records=[]
for n,f in enumerate([x for x in files if x['role']=='scene'],1):
    target=refs.get(group(f),[])
    record={'scene':f,'references':target}
    destination=output/f'{n:02d}'
    if not target:
        record['error']='No matching reference';records.append(record);continue
    command=[sys.executable,str(root/'scripts/evaluate_sam_dinov2.py'),'--input',str(source),'--output',str(destination),'--scene',f['id']+'.jpg','--references',*[r['id']+'.jpg' for r in target]]
    print(f"CASE {n}: {f['name']} ({len(target)} references)",flush=True)
    result=subprocess.run(command,cwd=root,capture_output=True,text=True,encoding='utf8',errors='replace') if not (destination/'results.json').exists() else subprocess.CompletedProcess(command,0,'Cached result','')
    (output/f'{n:02d}.log').write_text(result.stdout+result.stderr,encoding='utf8')
    if result.returncode:record['error']=result.stderr[-1200:]
    else:
        record['result']=json.loads((destination/'results.json').read_text())
        record['output']=str(destination)
    records.append(record)
    (output/'summary.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print('DONE' if not record.get('error') else 'ERROR',flush=True)
tiles=[]
for n,r in enumerate(records,1):
    tile=Image.new('RGB',(360,370),'white');d=ImageDraw.Draw(tile)
    d.text((5,5),f"{n}: {r['scene']['name']}",fill='black')
    if 'output' in r:
        image=Image.open(Path(r['output'])/'02-dinov2.jpg');image.thumbnail((350,330));tile.paste(image,((360-image.width)//2,30))
    else:d.text((5,40),'ERROR / missing reference',fill='red')
    tiles.append(tile)
for start in range(0,len(tiles),12):
    sheet=Image.new('RGB',(1440,1110),'#dddddd')
    for k,tile in enumerate(tiles[start:start+12]):sheet.paste(tile,((k%4)*360,(k//4)*370))
    sheet.save(output/f'contact-{start//12+1}.jpg')
print(f'Finished {len(records)} scenes',flush=True)
