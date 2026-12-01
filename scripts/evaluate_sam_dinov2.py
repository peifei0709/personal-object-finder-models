"""Local SAM/DINOv2 retrieval comparison; not an exact StableMatch reproduction."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps, ImageDraw
import pillow_heif
pillow_heif.register_heif_opener()
from transformers import pipeline, AutoImageProcessor, AutoModel

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--key', default='lotion')
parser.add_argument('--scene')
parser.add_argument('--references', nargs='+')
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)
scene = ImageOps.exif_transpose(Image.open(args.input / (args.scene or f'{args.key}_scene_01.JPG'))).convert('RGB')
scene.thumbnail((768, 768))
references = []
for name in (args.references or [f'{args.key}_front.JPG', f'{args.key}_back.JPG']):
    image = ImageOps.exif_transpose(Image.open(args.input / name)).convert('RGB')
    image.thumbnail((768, 768))
    references.append(image)
scene.save(args.output / 'scene.jpg')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Loading SAM base ({device})', flush=True)
sam = pipeline('mask-generation', model='facebook/sam-vit-base', device=0 if device == 'cuda' else -1)
result = sam(scene, points_per_side=8, points_per_batch=8, pred_iou_thresh=0.80, stability_score_thresh=0.90)
print(f"SAM returned {len(result['masks'])} masks", flush=True)
boxes, crops = [], []
for mask in result['masks']:
    import numpy as np
    mask = np.asarray(mask).astype(bool)
    ys, xs = np.where(mask)
    if len(xs) < 80:
        continue
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    if (box[2]-box[0])*(box[3]-box[1]) > scene.width*scene.height*0.6:
        continue
    foreground = Image.new('RGB', scene.size, 'white')
    foreground.paste(scene, mask=Image.fromarray(mask.astype('uint8')*255))
    crop = foreground.crop(box)
    side = max(crop.size)
    square = Image.new('RGB', (side, side), 'white')
    square.paste(crop, ((side-crop.width)//2, (side-crop.height)//2))
    boxes.append(box)
    crops.append(square)
if not crops:
    raise RuntimeError('No usable SAM proposals')
del sam
print('Loading DINOv2 small', flush=True)
processor = AutoImageProcessor.from_pretrained('facebook/dinov2-small')
model = AutoModel.from_pretrained('facebook/dinov2-small').to(device).eval()
def features(images):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images), 8):
            data = processor(images=images[start:start+8], return_tensors='pt').to(device)
            output = model(**data).last_hidden_state[:, 0]
            outputs.append(torch.nn.functional.normalize(output, dim=-1))
    return torch.cat(outputs)
scores = (features(crops) @ features(references).T).max(dim=1).values
ranking = scores.argsort(descending=True).tolist()
records = [{'index': i, 'box': boxes[i], 'cosine_similarity': float(scores[i])} for i in ranking]
for stage, indices, color in [('01-sam', range(len(boxes)), 'orange'), ('02-dinov2', ranking[:1], 'lime')]:
    preview = scene.copy()
    draw = ImageDraw.Draw(preview)
    for i in indices:
        draw.rectangle(boxes[i], outline=color, width=3)
        draw.text((boxes[i][0], boxes[i][1]), f'{i}: {scores[i]:.3f}', fill=color, stroke_width=1)
    preview.save(args.output / f'{stage}.jpg')
for rank, i in enumerate(ranking[:5]):
    crops[i].save(args.output / f'candidate-{rank+1}.jpg')
(args.output / 'results.json').write_text(json.dumps({'method': 'SAM ViT-B + DINOv2 small, masked square crops, max over available references', 'limitations': 'Pilot with 8x8 SAM point grid; no multi-object Stable Matching; no calibrated acceptance threshold', 'device': device, 'scene_size': scene.size, 'references': args.references or [f'{args.key}_front.JPG', f'{args.key}_back.JPG'], 'candidates': records}, indent=2))
print(json.dumps(records[:5]), flush=True)
