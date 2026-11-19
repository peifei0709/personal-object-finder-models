# Grounding DINO and Siamese inference service

The service exposes the `/infer` contract consumed by the application API. It
uses a broad registered-object category/name prompt for Grounding DINO, crops
all retained candidates, and selects the crop with the highest personalized
Siamese similarity. Registration may contain one legacy reference image or
three to five multi-angle reference images. Each candidate is compared with
every reference view, and the strongest view-specific similarity is used.

```powershell
pip install -r requirements-vision.txt
$env:SIAMESE_CHECKPOINT="checkpoints/siamese_staged_blocks3_cpu.pt"
uvicorn scripts.vision_service:app --host 0.0.0.0 --port 8000
```

For Cloud Run, keep the checkpoint in a private Cloud Storage bucket and set
`SIAMESE_CHECKPOINT_GCS_URI=gs://BUCKET/checkpoints/FILE.pt`. The runtime service
account needs `roles/storage.objectViewer` on that bucket. The service downloads
the checkpoint to temporary storage during startup; model weights are not
committed to Git.

Start the Node API with `$env:VISION_SERVICE_URL="http://127.0.0.1:8000"`.
The first service start downloads the configured Grounding DINO weights. GPU is
recommended; CPU inference is supported but is unlikely to meet interactive
latency requirements.

Defaults are `IDEA-Research/grounding-dino-tiny`, detection box threshold 0.10,
text threshold 0.10, and Siamese similarity threshold 0.8855402756. The lower
detection threshold prioritizes candidate recall because the personalized
matcher performs the next filtering stage. These values
are initial operating points. Candidate recall and end-to-end false confirmation
must be measured before treating them as final.
