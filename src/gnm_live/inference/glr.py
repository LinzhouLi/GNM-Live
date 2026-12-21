"""GLR-Large v4.0. Return ROI pixel coordinates and variances, not sigmas."""

import torch
from torch import nn

from gnm_live.inference.transformer import (
    HEAD_WIDTH,
    HEADS,
    MLP,
    WIDTH,
    Attention,
    CrossLayer,
    EncoderLayer,
    ImageEncoder,
    heads,
    linear,
    norm,
)

LANDMARKS = 729
RESOLUTION = 448


class FixedQueries(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.memory_norm = norm()
        self.kv = nn.Linear(WIDTH, 2 * WIDTH)
        self.register_buffer("query", torch.empty(1, HEADS, count, HEAD_WIDTH))
        self.attend = Attention()
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.register_buffer("skip", torch.empty(1, count, WIDTH))
        self.mlp = MLP(2048, normalized_skip=True)

    def forward(self, memory):
        k, v = linear(self.kv, self.memory_norm(memory)).chunk(2, dim=-1)
        x = self.attend(self.query, heads(k), heads(v))
        return self.mlp(linear(self.out, x, add=self.skip))


class CoordinateHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = norm()
        self.xy = nn.Linear(WIDTH, 2)

    def forward(self, x):
        normalized = self.norm(x.to(self.xy.weight.dtype))
        return self.xy(normalized).float(), normalized


class GLRLarge(nn.Module):
    """Four summary queries and eight successive coordinate estimates."""

    def __init__(self):
        super().__init__()
        self.encoder = ImageEncoder(RESOLUTION)
        self.adapt = nn.Linear(WIDTH, WIDTH)
        self.summary = FixedQueries(4)
        self.refine = nn.Sequential(EncoderLayer(2048), EncoderLayer(2048))
        self.landmarks = FixedQueries(LANDMARKS)
        self.decoder = nn.ModuleList(CrossLayer(glr=True) for _ in range(7))
        self.heads = nn.ModuleList(CoordinateHead() for _ in range(8))
        self.log_variance = nn.Linear(WIDTH, 1)

    def forward(self, image):
        memory = linear(self.adapt, self.encoder(image), gelu=True)
        summary = self.refine(self.summary(memory))
        memory = torch.cat((summary, memory), dim=1)
        features = self.landmarks(memory)
        raw, normalized = self.heads[0](features)
        for index, block in enumerate(self.decoder, 1):
            features = block(features, memory)
            delta, normalized = self.heads[index](features)
            raw = raw + delta
        variance = self.log_variance(normalized).float().exp() * (RESOLUTION / 2) ** 2
        # Invert the exporter's piecewise coordinate compression outside the crop.
        outside = raw.sign() / (2.0 - raw.abs().clamp_max(1.9999998807907104))
        xy = torch.where(raw.abs() <= 1.0, raw, outside)
        return (xy + 1) * ((RESOLUTION - 1) / 2), variance
