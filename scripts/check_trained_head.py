"""Check inference against stored predictions from the trained checkpoint."""
import sys,csv,json
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from object_finder_models.dinov2_head import load_matching_head
folder=root/'results/dinov2_insdet_head_v1'
head,threshold,provenance=load_matching_head(folder/'best.pt','cpu')
saved=torch.load(folder/'features.pt',map_location='cpu',weights_only=False)
lookup={p:i for i,p in enumerate(saved['paths'])}
rows=list(csv.DictReader((folder/'test_predictions.csv').open()))[:20]
with torch.inference_mode():
    for row in rows:
        a,b=[saved['features'][lookup[row[k]]].unsqueeze(0) for k in ['left','right']]
        score=float((head.encode(a)*head.encode(b)).sum())
        assert abs(score-float(row['tuned_score']))<1e-5,(score,row['tuned_score'])
result={'passed':True,'pairsChecked':len(rows),'check':'Loaded inference head reproduces saved held-out test scores within 1e-5',**provenance}
(folder/'inference-check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
