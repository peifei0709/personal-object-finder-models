"""Save verified tuning-job metadata without copying credentials."""
import sys,json
from pathlib import Path
from urllib.request import Request,urlopen
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate_gemini_spatial import access_token
uri='https://aiplatform.us.rep.googleapis.com/v1/projects/847271842583/locations/us/tuningJobs?pageSize=100'
request=Request(uri,headers={'Authorization':'Bearer '+access_token()})
with urlopen(request,timeout=30) as response:data=json.load(response)
root=Path(__file__).resolve().parents[1]
for job in data.get('tuningJobs',[]):
    name=job.get('tunedModelDisplayName','')
    if 'detailed-guidance-v2' not in name:continue
    keep=['name','state','baseModel','tunedModelDisplayName','createTime','startTime','endTime','supervisedTuningSpec','supervisedTuningDataStats','tunedModel','error']
    result={k:job[k] for k in keep if k in job}
    (root/'results/gemini_guidance_v2_job_metadata.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result.get(k) for k in ['name','state','tunedModelDisplayName','supervisedTuningSpec','tunedModel']},indent=2))
