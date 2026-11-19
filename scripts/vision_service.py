from __future__ import annotations

import base64
import inspect
import io
import os
import sys
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from object_finder_models.vision_pipeline import Candidate, VisionPipeline  # noqa: E402
from scripts.train_siamese import SiameseMobileNet, evaluation_transform  # noqa: E402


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
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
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
        encoded = value.split(",", 1)[1] if value.startswith("data:") else value
        return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    except Exception as error:
        raise HTTPException(status_code=400, detail="Invalid base64 image") from error


def create_pipeline() -> VisionPipeline:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(os.environ.get(
        "SIAMESE_CHECKPOINT",
        REPO_ROOT / "checkpoints/siamese_staged_blocks3_cpu.pt",
    ))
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


@app.on_event("startup")
def load_models():
    global pipeline
    pipeline = create_pipeline()


@app.get("/health")
def health():
    return {"status": "ok" if pipeline is not None else "loading"}


@app.post("/infer")
def infer(request: InferRequest):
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
    prompt = request.object.category or request.object.name
    return pipeline.infer(
        [decode_image(uri) for uri in reference_uris],
        decode_image(request.imageUri),
        prompt,
    )
