"""Numerical and threading defaults for GNM inference and fitting."""

import cv2
import torch


def configure():
    """Use reproducible FP32 math and bound CPU contention during tracking."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
