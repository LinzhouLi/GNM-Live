"""GMR v4.0 using the inference_with_camera_to_image signature."""

import torch
from torch import nn
from torch.nn import functional as F

from gnm_live.inference.transformer import (
    MLP,
    WIDTH,
    Attention,
    CrossLayer,
    ImageEncoder,
    heads,
    linear,
    norm,
)

RESOLUTION = 252


def rotation_matrices(six):
    """Gram-Schmidt on the columns in the order used by the GMR exporter."""

    def unit(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min(1e-7))

    first = unit(six[..., :3])
    third = unit(torch.linalg.cross(first, six[..., 3:]))
    second = torch.linalg.cross(third, first)
    return torch.stack((first, second, third), dim=-1)


class GMR(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ImageEncoder(RESOLUTION)
        self.register_buffer("frequencies", torch.empty(8))
        self.camera_in = nn.Linear(48, 256)
        self.camera_norm = norm(256)
        self.camera_out = nn.Linear(256, WIDTH)
        self.register_buffer("seed", torch.empty(1, 9, WIDTH))
        self.register_buffer("skip", torch.empty(1, 9, WIDTH))
        self.memory_norm = norm()
        self.kv = nn.Linear(WIDTH, 2 * WIDTH)
        self.q = nn.Linear(WIDTH, WIDTH)
        self.attend = Attention()
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.mlp = MLP(4096)
        self.decoder = nn.ModuleList(CrossLayer(glr=False) for _ in range(9))
        self.norm = norm()
        self.rotation = nn.Linear(WIDTH, 24)
        self.translation = nn.Linear(WIDTH, 3)
        self.identity = nn.Linear(WIDTH, 253)
        self.expression = nn.Linear(WIDTH, 383)

    def camera_token(self, focal, center):
        # A valid cropped pinhole camera has strictly positive focal lengths.
        f = focal.clamp_min(1e-6)
        ratios = torch.cat(((RESOLUTION / 2 - center) / f, RESOLUTION / f[:, :1]), -1)
        phase = self.frequencies[None, :, None].float() * ratios[:, None, :]
        values = torch.stack((phase.sin(), phase.cos()), -1).reshape(1, 48)
        token = self.camera_norm(self.camera_in(values.to(self.camera_in.weight.dtype)))
        return self.camera_out(F.gelu(token, approximate="tanh")).unsqueeze(1)

    def forward(self, image, camera):
        focal = camera.diagonal(dim1=-2, dim2=-1)[:, :2]
        center = camera[:, :2, 2]
        # Keep camera encoding and the four parameter readouts in their own
        # precision. Only the token crossing into the ViT uses its activation dtype.
        token = self.camera_token(focal, center).to(self.encoder.position.dtype)
        memory = torch.cat((token, self.encoder(image)), dim=1)
        k, v = linear(self.kv, self.memory_norm(memory)).chunk(2, dim=-1)
        x = self.attend(heads(linear(self.q, self.seed)), heads(k), heads(v))
        x = self.mlp(linear(self.out, x, add=self.skip))
        for block in self.decoder:
            x = block(x, memory)
        tokens = self.norm(x.to(self.norm.weight.dtype))[:, 4:]
        rot = rotation_matrices(self.rotation(tokens[:, 0]).float().view(1, 4, 6))
        offset = self.translation(tokens[:, 1]).float()
        depth = focal[:, :1] * 0.002 / F.softplus(offset[:, 2:]).clamp_min(1.1920929e-7)
        xy = (offset[:, :2] + RESOLUTION / 2 - center) / focal * depth
        return (
            self.identity(tokens[:, 2]).float(),
            self.expression(tokens[:, 3]).float(),
            rot,
            torch.cat((xy, depth), -1),
        )
