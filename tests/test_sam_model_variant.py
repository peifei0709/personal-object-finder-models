"""The current pretrained service must start without the experimental head."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import sam_dinov2_service as service


def test_base_mode_does_not_load_trained_checkpoint(monkeypatch):
    class Backbone:
        def cuda(self):
            return self

        def eval(self):
            return self

    def reject_checkpoint(*args, **kwargs):
        raise AssertionError('Pretrained app must not load the trained head')

    monkeypatch.setattr(service, 'variant', 'base')
    monkeypatch.setattr(service, 'head', None)
    monkeypatch.setattr(service, 'model', None)
    monkeypatch.setattr(service, 'sam', None)
    monkeypatch.setattr(service, 'processor', None)
    monkeypatch.setattr(service, 'threshold', None)
    monkeypatch.setattr(service, 'provenance', {})
    monkeypatch.setattr(service, 'model_name', 'SAM + pretrained DINOv2')
    monkeypatch.setattr(service.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(service, 'pipeline', lambda *a, **kw: object())
    monkeypatch.setattr(service.AutoImageProcessor, 'from_pretrained', lambda *a, **kw: object())
    monkeypatch.setattr(service.AutoModel, 'from_pretrained', lambda *a, **kw: Backbone())
    monkeypatch.setattr(service, 'load_matching_head', reject_checkpoint)
    service.load()
    assert service.health()['status'] == 'ok'
    assert service.health()['model'] == 'SAM + pretrained DINOv2'
    assert service.head is None
    assert service.infer(service.Request(object={}, imageUri=''))['status'] == 'no_candidate'
