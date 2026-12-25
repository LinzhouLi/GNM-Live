"""One model instance per GPU process. No tracking state crosses a sequence boundary."""

import json
import os
from argparse import Namespace
from time import perf_counter

import cv2
import numpy as np
import torch

from gnm_live.geometry.head_model import Head
from gnm_live.inference.pipeline import Frontend
from gnm_live.offline import MonocularFitter, MultiviewFitter
from gnm_live.runtime import configure
from gnm_live.viewer.appearance import viewer_head

from .acquire import collect
from .calibrated import dataset
from .export import monocular_export, training_arrays
from .preview import previews
from .vfhq import Clip


class Worker:
    def __init__(self):
        configure()
        self.frontend = None
        self.head = None
        self.renderer = None

    @torch.no_grad()
    def run(self, config, folder, threads):
        start = perf_counter()
        cv2.setRNGSeed(0)
        args = Namespace(**config)
        monocular = args.dataset == "vfhq"
        data = Clip(args, threads) if monocular else dataset(args)
        indexed = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        if self.frontend is None:
            self.frontend = Frontend(data.width, data.height)
            self.head = Head()
            self.renderer = viewer_head(self.head)
        elif (self.frontend.width, self.frontend.height) != (data.width, data.height):
            self.frontend.configure_input(data.width, data.height)
        ready = perf_counter()
        measurements, boxes, photos, counters = collect(
            data, self.frontend, args.min_views, threads, args.previews
        )
        acquired = perf_counter()
        if monocular:
            fitter = MonocularFitter(measurements, head=self.head, frame_step=args.frame_step)
        else:
            fitter = MultiviewFitter(measurements, args.min_views, head=self.head)
        result = fitter.fit(args.keyframes)
        del fitter  # Release per-sequence CUDA graphs before rendering previews.
        if not result["frame_reliable"].any():
            raise ValueError("No reliable fit after refinement")
        fitted = perf_counter()
        metadata = monocular_export(result, measurements) if monocular else {}
        result.update(training_arrays(self.head, result, measurements, boxes))
        np.savez(folder / "tracking_results.npz", **result)
        previews(folder, self.renderer, data, result, photos, args.previews)
        reasons, counts = np.unique(result["view_status"], return_counts=True)
        summary = dict(
            config=config,
            pid=os.getpid(),
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            width=data.width,
            height=data.height,
            frames=len(data.ids),
            reliable=int(result["frame_reliable"].sum()),
            keyframes=len(result["keyframe_ids"]),
            identity_cost=result["identity_cost"].tolist(),
            views=dict(zip(reasons.tolist(), counts.tolist(), strict=True)),
            median_view_error_px=float(np.nanmedian(result["error_px"])),
            times=dict(
                index=indexed - start,
                setup=ready - indexed,
                acquire=acquired - ready,
                fit=fitted - acquired,
                export=perf_counter() - fitted,
                **counters,
            ),
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            files={p.name: p.stat().st_size for p in folder.iterdir()},
            seconds=perf_counter() - start,
            **metadata,
        )
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
