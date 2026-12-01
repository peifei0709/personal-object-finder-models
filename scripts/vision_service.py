from __future__ import annotations

import base64
import inspect
import io
import os
import pathlib
import sys
import tempfile
import traceback
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
try:
    from google.cloud import storage
except ImportError:  # Local-only evaluation does not need Google Cloud Storage.
    storage = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from object_finder_models.vision_pipeline import Candidate, VisionPipeline  # noqa: E402
from object_finder_models.siamese import SiameseMobileNet, evaluation_transform  # noqa: E402


class RegisteredObject(BaseModel):
    id: str
    name: str
    description: str
    category: str | None = None
    context: str | None = None
    referenceImageUri: str | None = None
    referenceImageUris: list[str] | None = None


class InferRequest(BaseModel):
    object: RegisteredObject
    imageUri: str
    debug: bool = False


class GroundingDinoDetector:
    def __init__(self, model_name: str, device: torch.device):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(device).eval()
        parameters = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
        self.box_threshold_argument = "threshold" if "threshold" in parameters else "box_threshold"

    @torch.inference_mode()
    def detect(self, image: Image.Image, prompt: str):
        prompt = prompt.strip().lower()
        if not prompt.endswith("."):
            prompt += "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        post_process_arguments = {
            self.box_threshold_argument: float(os.environ.get("GROUNDING_BOX_THRESHOLD", "0.10")),
            "text_threshold": float(os.environ.get("GROUNDING_TEXT_THRESHOLD", "0.10")),
            "target_sizes": [image.size[::-1]],
        }
        processed = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, **post_process_arguments
        )[0]
        labels = processed.get("text_labels", processed.get("labels", []))
        return [
            Candidate(tuple(float(value) for value in box), float(score), str(label))
            for box, score, label in zip(processed["boxes"], processed["scores"], labels)
        ]


class SiameseMatcher:
    def __init__(self, checkpoint_path: Path, device: torch.device):
        self.device = device
        self.transform = evaluation_transform()
        self.model = SiameseMobileNet(freeze_backbone=False).to(device)
        checkpoint = load_cross_platform_checkpoint(checkpoint_path, device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    @torch.inference_mode()
    def score(self, reference: Image.Image, candidates):
        reference_tensor = self.transform(reference.convert("RGB")).unsqueeze(0).to(self.device)
        reference_embedding = self.model.encode(reference_tensor)
        batch = torch.stack([self.transform(image.convert("RGB")) for image in candidates]).to(self.device)
        candidate_embeddings = self.model.encode(batch)
        return (candidate_embeddings * reference_embedding).sum(dim=1).cpu().tolist()


def decode_image(value: str) -> Image.Image:
    try:
        if value.startswith("gs://"):
            if storage is None:
                raise RuntimeError("google-cloud-storage is required for gs:// images")
            bucket_name, blob_name = value[5:].split("/", 1)
            content = storage.Client().bucket(bucket_name).blob(blob_name).download_as_bytes()
            return ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert("RGB")
        encoded = value.split(",", 1)[1] if value.startswith("data:") else value
        return ImageOps.exif_transpose(
            Image.open(io.BytesIO(base64.b64decode(encoded)))
        ).convert("RGB")
    except Exception as error:
        raise HTTPException(status_code=400, detail="Invalid base64 image") from error


def load_cross_platform_checkpoint(checkpoint_path: Path, device: torch.device):
    """Load trusted project checkpoints saved on Windows from a Linux container."""
    if os.name == "nt":
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    windows_path = pathlib.WindowsPath
    try:
        pathlib.WindowsPath = pathlib.PosixPath
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    finally:
        pathlib.WindowsPath = windows_path


def resolve_checkpoint() -> Path:
    local_path = Path(os.environ.get(
        "SIAMESE_CHECKPOINT",
        REPO_ROOT / "checkpoints/siamese_staged_blocks3_cpu.pt",
    ))
    if local_path.exists():
        return local_path
    gcs_uri = os.environ.get("SIAMESE_CHECKPOINT_GCS_URI")
    if not gcs_uri or not gcs_uri.startswith("gs://"):
        raise FileNotFoundError(
            f"Checkpoint not found at {local_path}; set SIAMESE_CHECKPOINT_GCS_URI"
        )
    if storage is None:
        raise RuntimeError("google-cloud-storage is required for a GCS checkpoint")
    bucket_name, blob_name = gcs_uri[5:].split("/", 1)
    destination = Path(tempfile.gettempdir()) / Path(blob_name).name
    storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(destination)
    return destination


def detector_prompt(registered_object: RegisteredObject) -> str:
    """Favor candidate recall; the personalized matcher removes distractors."""
    terms = [
        registered_object.category,
        registered_object.name,
        registered_object.description,
        "bottle",
        "container",
    ]
    return ". ".join(term.strip() for term in terms if term and term.strip())


def create_pipeline() -> VisionPipeline:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint()
    detector = GroundingDinoDetector(
        os.environ.get("GROUNDING_DINO_MODEL", "IDEA-Research/grounding-dino-tiny"),
        device,
    )
    matcher = SiameseMatcher(checkpoint, device)
    return VisionPipeline(
        detector,
        matcher,
        match_threshold=float(os.environ.get("MATCH_THRESHOLD", "0.8855402756")),
    )


app = FastAPI(title="Personal Object Finder Vision Service")
pipeline: VisionPipeline | None = None
pipeline_error: str | None = None


def load_models():
    global pipeline, pipeline_error
    try:
        pipeline = create_pipeline()
    except Exception as error:
        pipeline_error = f"{type(error).__name__}: {error}"
        traceback.print_exc()


@app.on_event("startup")
def start_model_loading():
    # Do not accept traffic until both models are ready. Cloud Run keeps the
    # request pending during a cold start instead of returning repeated 503s.
    load_models()


@app.get("/health")
def health():
    if pipeline_error:
        return {"status": "error", "detail": pipeline_error}
    return {"status": "ok" if pipeline is not None else "loading"}


@app.post("/infer")
def infer(request: InferRequest):
    if pipeline_error:
        raise HTTPException(status_code=503, detail=f"Model loading failed: {pipeline_error}")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models are still loading")
    reference_uris = request.object.referenceImageUris or []
    if not reference_uris and request.object.referenceImageUri:
        reference_uris = [request.object.referenceImageUri]
    if not reference_uris:
        return {
            "status": "uncertain",
            "message": "This object has no registration images. Register it again with photos.",
        }
    prompt = detector_prompt(request.object)
    return pipeline.infer(
        [decode_image(uri) for uri in reference_uris],
        decode_image(request.imageUri),
        prompt,
        debug=request.debug,
    )
