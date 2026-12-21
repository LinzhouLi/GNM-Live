"""Single-face inference with the original FaceBoxesV2 PyTorch checkpoint.

Architecture adapted from https://github.com/jhb86253817/FaceBoxesV2
under the MIT license (third_party/FaceBoxesV2/LICENSE).
"""

from itertools import product

import cv2
import torch
from torch import nn
from torch.nn import functional as F

from gnm_live.cuda.graphs import Graph
from gnm_live.layout import FACEBOXES_PATH, MODEL_DOWNLOAD

SIDE = 512
MIN_SCORE = 0.6


class FaceNotFound(RuntimeError):
    """No reliable initial detection. Retry on the next frame."""


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs, kernel=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False)
        self.bn = nn.BatchNorm2d(outputs)
        self.relu = nn.ReLU(inplace=True)


class Inception(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch1x1 = ConvBlock(128, 32, 1)
        self.branch1x1_2 = ConvBlock(128, 32, 1)
        self.branch3x3_reduce = ConvBlock(128, 24, 1)
        self.branch3x3 = ConvBlock(24, 32)
        self.branch3x3_reduce_2 = ConvBlock(128, 24, 1)
        self.branch3x3_2 = ConvBlock(24, 32)
        self.branch3x3_3 = ConvBlock(32, 32)

    def forward(self, x):
        pooled = F.avg_pool2d(x, 3, stride=1, padding=1)
        short = self.branch3x3(self.branch3x3_reduce(x))
        long = self.branch3x3_3(self.branch3x3_2(self.branch3x3_reduce_2(x)))
        return torch.cat((self.branch1x1(x), self.branch1x1_2(pooled), short, long), dim=1)


def anchors():
    """Match the location head's row, column and dense-anchor order."""
    boxes = []
    offsets = {32: (0, 0.25, 0.5, 0.75), 64: (0, 0.5)}
    for stride, sizes in [(32, (32, 64, 128)), (64, (256,)), (128, (512,))]:
        for row, col in product(range(SIDE // stride), repeat=2):
            for size in sizes:
                for dy, dx in product(offsets.get(size, (0.5,)), repeat=2):
                    boxes.append(((col + dx) * stride, (row + dy) * stride, size, size))
    return torch.tensor(boxes, dtype=torch.float32) / SIDE


class FaceBoxesV2(nn.Module):
    """The published network with a fixed-size, single-image box decoder."""

    def __init__(self):
        super().__init__()
        self.conv1 = ConvBlock(3, 8, stride=2)
        self.conv2 = ConvBlock(8, 16, stride=2)
        self.conv3 = ConvBlock(16, 32, stride=2)
        self.conv4 = ConvBlock(32, 64, stride=2)
        self.conv5 = ConvBlock(64, 128, stride=2)
        self.inception1 = Inception()
        self.inception2 = Inception()
        self.inception3 = Inception()
        self.conv6_1 = ConvBlock(128, 128, 1)
        self.conv6_2 = ConvBlock(128, 256, stride=2)
        self.conv7_1 = ConvBlock(256, 128, 1)
        self.conv7_2 = ConvBlock(128, 256, stride=2)
        self.loc = self._heads(4)
        self.conf = self._heads(2)
        self.register_buffer("priors", anchors(), persistent=False)
        mean = torch.tensor([104.0, 117.0, 123.0]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)

    @staticmethod
    def _heads(width):
        return nn.ModuleList(
            nn.Conv2d(channels, count * width, 3, padding=1)
            for channels, count in ((128, 21), (256, 1), (256, 1))
        )

    def forward(self, bgr):
        x = bgr.permute(0, 3, 1, 2).float() - self.mean
        x = self.conv3(self.conv2(self.conv1(x)))
        x = self.conv5(self.conv4(x))
        fine = self.inception3(self.inception2(self.inception1(x)))
        medium = self.conv6_2(self.conv6_1(fine))
        coarse = self.conv7_2(self.conv7_1(medium))
        offsets, logits = [], []
        for feature, loc, conf in zip((fine, medium, coarse), self.loc, self.conf, strict=True):
            offsets.append(loc(feature).permute(0, 2, 3, 1).reshape(-1, 4))
            logits.append(conf(feature).permute(0, 2, 3, 1).reshape(-1, 2))

        # For a single track only the highest-scoring proposal is needed.
        score, index = torch.cat(logits).softmax(dim=1)[:, 1].max(dim=0)
        anchor = self.priors.index_select(0, index[None])
        delta = torch.cat(offsets).index_select(0, index[None])
        center = anchor[:, :2] + 0.1 * delta[:, :2] * anchor[:, 2:]
        radius = 0.5 * anchor[:, 2:] * (delta[:, 2:] * 0.2).exp()
        box = torch.cat((center - radius, center + radius), dim=1)
        return (box[0] * SIDE + 0.5).trunc(), score


class FaceDetector:
    """Load once and run on initial acquisition and after tracking loss."""

    def __init__(self, device="cuda"):
        if not FACEBOXES_PATH.is_file():
            raise FileNotFoundError(f"Missing {FACEBOXES_PATH}. Run {MODEL_DOWNLOAD}")
        state = torch.load(FACEBOXES_PATH, map_location="cpu", weights_only=True)
        # The authors saved a DataParallel state dict with a "module." prefix.
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
        self.model = FaceBoxesV2()
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False).to(device)
        self.sample = torch.zeros((1, SIDE, SIDE, 3), device=device, dtype=torch.uint8)
        self.compiled = Graph(lambda: self.model(self.sample)) if self.sample.is_cuda else None

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        side = max(h, w)
        padded = cv2.copyMakeBorder(bgr, 0, side - h, 0, side - w, cv2.BORDER_CONSTANT)
        pixels = cv2.resize(padded, (SIDE, SIDE))
        self.sample.copy_(torch.from_numpy(pixels[None]))
        box, confidence = self.compiled() if self.compiled is not None else self.model(self.sample)
        if not float(confidence) >= MIN_SCORE:
            raise FaceNotFound("No reliable face detection")
        return box * (side / SIDE)

