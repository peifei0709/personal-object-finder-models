"""Run a fixed ten-scene Drive subset locally, with explicit model provenance.

Gemini verification is a model response, never a ground-truth accuracy label.
"""
import base64,io,json,time,sys,html
from pathlib import Path
from urllib.request import Request,urlopen
from PIL import Image,ImageOps,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate_gemini_spatial import access_token,endpoint

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/drive-trained-comparison'
OUT.mkdir(parents=True,exist_ok=True)
TUNED='projects/847271842583/locations/us/endpoints/5520040952644763648'
CASES=[1,2,4,8,20,23,27,31,35,36]

def post(url,body,token=None):
    headers={'Content-Type':'application/json'}
    if token:headers['Authorization']='Bearer '+token
    with urlopen(Request(url,json.dumps(body).encode(),headers,method='POST'),timeout=180) as r:return json.load(r)

def jpeg(path):
    with Image.open(path) as source:im=ImageOps.exif_transpose(source).convert('RGB');im.thumbnail((1024,1024))
    b=io.BytesIO();im.save(b,format='JPEG',quality=85)
    return base64.b64encode(b.getvalue()).decode()

def gemini(token,model,row,vision):
    prompt='\n'.join([
        'Help a blind or low-vision user find the exact registered object in the current scene.',
        'All reference photos show the same physical item from different angles. Match any view.',
        f'Target: {row["scene"]["group"]}. Candidate pixel box [left,top,right,bottom]: {vision["box"]}.',
        'Check that candidate against the references. Return mismatch if it is not the same object.',
        'For a match give one or two short sentences: first name the supporting surface or container, then the position relative to visible landmarks, such as on the table, in front of the laptop.',
        'Do not give only center of image. Do not invent surfaces, relationships, or distance.',
        'Return JSON only: {"verification":"match","box_2d":[ymin,xmin,ymax,xmax],"guidance":"location"}.',
        'box_2d must tightly enclose the target with integer coordinates 0 to 1000. For mismatch use null box_2d.',
    ])
    parts=[{'text':prompt}]
    for n,ref in enumerate(row['references'],1):parts.extend([{'text':f'Reference view {n}:'},{'inlineData':{'mimeType':'image/jpeg','data':jpeg(ref['path'])}}])
    parts.extend([{'text':'Current scene:'},{'inlineData':{'mimeType':'image/jpeg','data':jpeg(row['scene']['path'])}}])
    body={'contents':[{'role':'user','parts':parts}],'generationConfig':{'temperature':0,'maxOutputTokens':256,'responseMimeType':'application/json','thinkingConfig':{'thinkingLevel':'MINIMAL'}}}
    start=time.perf_counter();response=post(endpoint('nimble-alpha-511121-q9','us',model),body,token)
    text=''.join(p.get('text','') for p in response['candidates'][0].get('content',{}).get('parts',[]))
    try:parsed=json.loads(text)
    except ValueError:parsed={'parseError':True,'raw':text}
    return {'model':model,'seconds':time.perf_counter()-start,'response':parsed}

def draw(source,dest,boxes,color):
    im=ImageOps.exif_transpose(Image.open(source)).convert('RGB');d=ImageDraw.Draw(im)
    for b in boxes:d.rectangle(tuple(b),outline=color,width=3)
    im.save(dest,quality=90)

def main():
    token=access_token();rows=json.loads((ROOT/'configs/drive_scene_manifest.json').read_text());records=[]
    for row in rows:
        for image in [row['scene'],*row['references']]:
            image['path']=str(ROOT/image['path'])
    for index in CASES:
        row=rows[index-1];folder=OUT/f'{index:02d}';folder.mkdir(exist_ok=True)
        record={'case':index,'scene':row['scene']['name'],'references':[r['name'] for r in row['references']],'humanReview':'pending','notes':'Fixed diagnostic subset; no new training or label-based threshold selection.'}
        saved=folder/'result.json'
        if saved.exists():records.append(json.loads(saved.read_text()));continue
        try:
            start=time.perf_counter();vision=post('http://127.0.0.1:8099/infer',{'object':{'referenceImageUris':['data:image/jpeg;base64,'+jpeg(r['path']) for r in row['references']]},'imageUri':'data:image/jpeg;base64,'+jpeg(row['scene']['path'])})
            record['visionSeconds']=time.perf_counter()-start;record['vision']=vision
            (folder/'scene.jpg').write_bytes(base64.b64decode(jpeg(row['scene']['path'])))
            draw(row['references'][0]['path'],folder/'reference.jpg',[],'white')
            draw(folder/'scene.jpg',folder/'sam.jpg',vision.get('candidateBoxes',[vision['box']]),'#ee9900')
            draw(folder/'scene.jpg',folder/'dinov2.jpg',[vision['box']],'#174ea6')
            # Evaluate the top proposal even when below threshold, but label this diagnostic branch.
            record['appWouldProceedToGemini']=vision['status']=='matched'
            for label,model in [('base','gemini-3.5-flash'),('tuned',TUNED)]:
                try:record[label]=gemini(token,model,row,vision)
                except Exception as error:record[label]={'model':model,'error':str(error)}
                result=record[label].get('response',{});box=result.get('box_2d');im=Image.open(folder/'scene.jpg');w,h=im.size;im.close()
                boxes=[[box[1]*w/1000,box[0]*h/1000,box[3]*w/1000,box[2]*h/1000]] if isinstance(box,list) and len(box)==4 else []
                draw(folder/'scene.jpg',folder/f'{label}.jpg',boxes,'#16824d')
        except Exception as error:record['error']=str(error)
        saved.write_text(json.dumps(record,indent=2),encoding='utf8');records.append(record)
        (OUT/'summary.json').write_text(json.dumps(records,indent=2),encoding='utf8')
        print(f'{len(records)}/10 {record["scene"]}: {record.get("vision",{}).get("status",record.get("error"))}',flush=True)
    (OUT/'summary.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    cards=[]
    for r in records:
        n=f'{r["case"]:02d}';figs=''.join(f'<figure><figcaption>{name}</figcaption><img src="{n}/{file}.jpg"></figure>' for name,file in [('Reference','reference'),('SAM candidates','sam'),('Pretrained DINOv2','pretrained'),('Trained DINOv2 head','dinov2'),('Base Gemini','base'),('Tuned Gemini','tuned')])
        text='<br>'.join(html.escape(label+': '+str(r.get(label,{}).get('response',r.get(label,{}).get('error','')))) for label in ['base','tuned'])
        cards.append(f'<section><h2>{n}. {html.escape(r["scene"])}</h2><p>Human review: {r["humanReview"]}. Head passes fixed match threshold: {r.get("appWouldProceedToGemini")}. These trained-head proposals are development diagnostics; the current app uses pretrained matching. Box validity: base={r.get("base",{}).get("validBox")}, tuned={r.get("tuned",{}).get("validBox")}</p><div class="row">{figs}</div><p>{text}</p></section>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Trained model Drive comparison</title><style>body{font:17px Arial;background:#f2f5fa;color:#12213a;margin:24px}section{background:white;border-radius:16px;padding:20px;margin:18px 0}.row{display:flex;gap:12px;overflow:auto}figure{margin:0;flex:1;min-width:140px}img{width:100%}p{line-height:1.5}</style><h1>Drive tests: trained matching head and Gemini</h1><p>Ten development diagnostic scenes. The current app uses pretrained DINOv2 and Base Gemini. Model verification is not measured accuracy. Below-threshold proposals are evaluated separately and do not count as accepted app detections.</p>'+''.join(cards),encoding='utf8')

if __name__=='__main__':main()
