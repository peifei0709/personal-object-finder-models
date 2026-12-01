import json
from pathlib import Path
from html import escape
from PIL import Image,ImageDraw,ImageOps
root=Path(__file__).resolve().parents[1]
p=root/'results/sam-dinov2-drive-full'
rows=json.loads((p/'summary.json').read_text())
cards=[];tiles=[]
for n,row in enumerate(rows,1):
 d=p/f'{n:02d}'
 result=json.loads((d/'03-gemini.json').read_text()) if (d/'03-gemini.json').exists() else {}
 panels=[('Reference',Path(row['references'][0]['path'])),('SAM',d/'01-sam.jpg'),('DINOv2',d/'02-dinov2.jpg'),('Gemini',d/'03-gemini.jpg')]
 tile=Image.new('RGB',(1000,360),'white');draw=ImageDraw.Draw(tile);draw.text((8,5),f"{n}. {row['scene']['name']}",fill='black')
 for k,(label,path) in enumerate(panels):
  draw.text((k*250+8,25),label,fill='black')
  if path.exists():
   image=ImageOps.exif_transpose(Image.open(path)).convert('RGB');image.thumbnail((240,300));tile.paste(image,(k*250+(250-image.width)//2,50))
 tiles.append(tile)
 imgs=''.join(f'<figure><figcaption>{label}</figcaption><img src="{escape(path.relative_to(root).as_posix() if label=="Reference" else path.relative_to(p).as_posix()) if label!="Reference" else "../../"+escape(path.relative_to(root).as_posix())}"></figure>' for label,path in panels if path.exists())
 cards.append(f'<section><h2>{n}. {escape(row["scene"]["name"])}</h2><div>{imgs}</div><p>{escape(result.get("guidance",row.get("error","")))}</p></section>')
for start in range(0,len(tiles),6):
 sheet=Image.new('RGB',(2000,1080),'#ddd')
 for j,tile in enumerate(tiles[start:start+6]):sheet.paste(tile,((j%2)*1000,(j//2)*360))
 sheet.save(p/f'comparison-{start//6+1}.jpg')
(p/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Drive photo tests</title><style>body{font-family:Arial;max-width:1400px;margin:auto}section{border-bottom:2px solid #ddd;padding:20px}div{display:flex}figure{width:24%;margin:4px}img{width:100%;max-height:450px;object-fit:contain}</style><h1>Drive photo tests</h1><p>SAM + DINOv2 selection and Gemini check. Model responses require visual review; match is not a measured success rate.</p>'+''.join(cards),encoding='utf8')
