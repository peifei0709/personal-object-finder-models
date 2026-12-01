"""Inference definition of the student-trained, frozen-backbone matching head."""
from pathlib import Path
import hashlib
import torch
from torch import nn


class DinoMatchingHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(384, 384, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(2.9957))
        self.bias = nn.Parameter(torch.tensor(-10.))

    def encode(self, features):
        return nn.functional.normalize(features + self.projection(features), dim=-1)


def load_matching_head(path, device):
    path = Path(path)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint['backbone'] != 'facebook/dinov2-small':
        raise ValueError('Matching head requires DINOv2-small')
    head = DinoMatchingHead().to(device).eval()
    head.load_state_dict(checkpoint['head'], strict=True)
    threshold = float(checkpoint['threshold'])
    if not -1 <= threshold <= 1:
        raise ValueError('Invalid matching threshold')
    return head, threshold, {
        'backbone': checkpoint['backbone'],
        'headEpoch': int(checkpoint['epoch']),
        'headSha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'trainingScope': 'student-trained residual matching head; frozen backbone',
        'threshold': threshold,
    }
