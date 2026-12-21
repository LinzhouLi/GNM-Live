"""ViT trunk and attention primitives shared by the two GNM v4.0 exports."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 1024
HEADS = 16
HEAD_WIDTH = 64
PATCH = 14
DEPTH = 24
MIN_IMAGE_TOKENS = (252 // PATCH) ** 2 + 2  # 18 x 18 patches plus two GMR prefixes


def norm(dim=WIDTH):
    return nn.LayerNorm(dim, eps=1e-6)


def linear(op, x, *, gelu=False, add=None):
    engine = getattr(op, "engine", None) if x.shape[1] > 4 else None
    if engine is None:
        out = op(x)
    else:
        return engine.linear(op, x, gelu, add)
    if gelu:
        out = F.gelu(out, approximate="tanh")
    return out if add is None else out + add


def heads(x):
    return x.view(1, -1, HEADS, HEAD_WIDTH).transpose(1, 2)


class Attention(nn.Module):
    """The query scale is folded into the exported weights, including fixed queries."""

    def __init__(self):
        super().__init__()
        self.tile = None

    def forward(self, q, k, v):
        # Both ViTs use 16 heads of width 64. The tiny decoder self-attention
        # (4 or 9 tokens) stays on SDPA. GMR image memory starts at 326 tokens.
        if self.tile is not None and k.shape[2] >= MIN_IMAGE_TOKENS:
            from gnm_live.inference.attention import attention

            return attention(q, k, v, self.tile)
        out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        return out.transpose(1, 2).reshape(1, -1, WIDTH)


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = norm()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.attend = Attention()
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        q, k, v = linear(self.qkv, self.norm(x)).chunk(3, dim=-1)
        return linear(self.out, self.attend(heads(q), heads(k), heads(v)), add=x)


class MLP(nn.Module):
    """GLR cross-attention uses a normalized skip. The encoder uses the raw skip."""

    def __init__(self, hidden, *, normalized_skip=False):
        super().__init__()
        self.norm = norm()
        self.up = nn.Linear(WIDTH, hidden)
        self.down = nn.Linear(hidden, WIDTH)
        self.normalized_skip = normalized_skip

    def forward(self, x):
        normalized = self.norm(x)
        hidden = linear(self.up, normalized, gelu=True)
        return linear(self.down, hidden, add=normalized if self.normalized_skip else x)


class EncoderLayer(nn.Module):
    def __init__(self, hidden=4096):
        super().__init__()
        self.attention = SelfAttention()
        self.mlp = MLP(hidden)

    def forward(self, x):
        return self.mlp(self.attention(x))


class ImageEncoder(nn.Module):
    def __init__(self, resolution):
        super().__init__()
        patches = (resolution // PATCH) ** 2
        self.patch = nn.Conv2d(3, WIDTH, PATCH, stride=PATCH)
        self.register_buffer("position", torch.empty(1, patches, WIDTH))
        self.register_buffer("prefix", torch.empty(1, 2, WIDTH))
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(DEPTH))
        self.norm = norm()

    def forward(self, rgb):
        # Both TFLite graphs consume raw RGB intensities. Normalization has
        # already been folded into the convolution's weights and bias.
        pixels = rgb.permute(0, 3, 1, 2).to(self.patch.weight.dtype)
        x = self.patch(pixels).flatten(2).transpose(1, 2).to(self.position.dtype) + self.position
        x = torch.cat((self.prefix, x), dim=1)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class CrossLayer(nn.Module):
    def __init__(self, *, glr):
        super().__init__()
        self.attention = nn.Identity() if glr else SelfAttention()
        self.query_norm = norm()
        self.memory_norm = norm()
        self.q = nn.Linear(WIDTH, WIDTH)
        self.kv = nn.Linear(WIDTH, 2 * WIDTH)
        self.attend = Attention()
        self.out = nn.Linear(WIDTH, WIDTH)
        self.mlp = MLP(2048 if glr else 4096, normalized_skip=glr)

    def forward(self, x, memory):
        x = self.attention(x)
        query = linear(self.q, self.query_norm(x))
        k, v = linear(self.kv, self.memory_norm(memory)).chunk(2, dim=-1)
        y = self.attend(heads(query), heads(k), heads(v))
        return self.mlp(linear(self.out, y, add=x))
