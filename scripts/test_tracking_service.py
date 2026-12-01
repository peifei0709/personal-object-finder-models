"""Synthetic frame checks; these do not measure real camera tracking accuracy."""
import base64,io,json,urllib.request
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[1]
path=root/'results/sam-dinov2-drive-full/08'
image=Image.open(path/'scene.jpg').convert('RGB')
y,x,Y,X=json.loads((path/'03-gemini.json').read_text())['box_2d']
box=[x/1000,y/1000,X/1000,Y/1000]
def uri(im):
    b=io.BytesIO();im.save(b,format='JPEG');return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
def post(route,body):
    req=urllib.request.Request('http://127.0.0.1:8097'+route,data=json.dumps(body).encode(),headers={'content-type':'application/json'})
    return json.load(urllib.request.urlopen(req))
session=post('/track/start',{'imageUri':uri(image),'box':box})['sessionId']
same=post('/track/update',{'sessionId':session,'imageUri':uri(image)})
assert same['status']=='tracking',same
shifted=Image.new('RGB',image.size);shifted.paste(image,(8,0))
movement=post('/track/update',{'sessionId':session,'imageUri':uri(shifted)})
assert movement['status']=='tracking',movement
assert movement['box'][0]>same['box'][0],movement
lost=post('/track/update',{'sessionId':session,'imageUri':uri(Image.new('RGB',image.size,'white'))})
assert lost['status']=='lost',lost
invalid=post('/track/update',{'sessionId':'unknown','imageUri':uri(image)})
assert invalid['status']=='lost'
output=root/'results/tracking-trial';output.mkdir(exist_ok=True)
(output/'synthetic-checks.json').write_text(json.dumps({'type':'synthetic checks only','same_frame':same,'shifted_8px':movement,'blank_frame':lost,'unknown_session':invalid},indent=2))
print('PASS: same frame, shifted frame, blank/lost frame and unknown session')

# Exercise the latest acquisition code directly, independently of a running service revision.
import tracking_service as service
acquired=service.start(service.Frame(imageUri=uri(image),currentImageUri=uri(shifted),box=box))
assert acquired['status']=='tracking',acquired
rejected=service.start(service.Frame(imageUri=uri(image),currentImageUri=uri(Image.new('RGB',image.size,'white')),box=box))
assert rejected['status']=='lost',rejected
service.stop(service.Frame(imageUri='',sessionId=acquired['sessionId']))
(output/'acquisition-checks.json').write_text(json.dumps({'type':'synthetic reacquisition checks','shifted_current_frame':acquired,'blank_current_frame':rejected},indent=2))
print('PASS: current-frame acquisition and low-confidence rejection')
