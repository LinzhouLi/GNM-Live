"""Opt in with GNM_LIVE_TEST_VIDEO pointing to a local clip starting with a face."""

import os
import unittest

import cv2
import numpy as np
import torch

from gnm_live import HeadTracker, TrackerConfig
from gnm_live.geometry.landmarks import neck_and_back_masks
from gnm_live.geometry.render import overlay
from gnm_live.tracking.regions import region_masks
from gnm_live.viewer.appearance import viewer_head


@unittest.skipUnless(
    os.environ.get("GNM_LIVE_TEST_VIDEO"), "requires prepared assets and a local clip"
)
class IntegrationTests(unittest.TestCase):
    def test_live_switch_loss_and_reacquisition(self):
        cap = cv2.VideoCapture(os.environ["GNM_LIVE_TEST_VIDEO"])
        try:
            bgr = cap.read()[1]
        finally:
            cap.release()
        with HeadTracker() as tracker:
            initial = tracker.track(bgr, 0)
            stream = tracker._stream
            pipe = stream.pipeline
            frontend = pipe.frontend
            stream.set_mode("first")
            tracker.set_controls(velocity=12345, lips=0.002)
            self.assertEqual(tracker.track(bgr, 0.03).index, 1)
            self.assertEqual(frontend.gmr_calls, 1)
            self.assertEqual(pipe.tuning["velocity"].item(), 12345)
            stream.set_mode("every")
            current = tracker.track(bgr, 0.06)
            self.assertEqual(current.index, 2)
            self.assertEqual(frontend.gmr_calls, 2)
            self.assertEqual(frontend.detections, 1)
            self.assertTrue(torch.equal(current.camera.values, initial.camera.values))
            pipe.validate(3)
            gray = np.full_like(bgr, 128)
            self.assertIsNone(tracker.track(gray, 0.09))
            self.assertLess(frontend.confidence, 0.5)
            self.assertEqual(frontend.gmr_calls, 2)
            self.assertIsNone(tracker.track(gray, 0.12))
            resumed = tracker.track(bgr, 0.15)
            self.assertEqual(resumed.index, 0)
            self.assertEqual(frontend.detections, 1)
            self.assertEqual(frontend.gmr_calls, 1)
            self.assertEqual(pipe.tuning.values["velocity"], 12345)

    def test_recording_uses_skin_uvs(self):
        from types import SimpleNamespace

        from gnm_live.layout import GNM_HEAD, MODEL

        with np.load(MODEL / GNM_HEAD) as model:
            triangles = torch.as_tensor(model["triangles"], dtype=torch.int32, device="cuda")
            xyz = torch.as_tensor(model["template_vertex_positions"], device="cuda")
        view = viewer_head(SimpleNamespace(triangles=triangles))
        self.assertEqual(view.uv.shape, (*view.triangles.shape, 2))
        self.assertTrue((view.uv < 0).any() and (view.uv > 0).any())
        xyz = xyz * xyz.new_tensor([1, -1, -1]) + xyz.new_tensor([0, 0.262, 0.55])
        camera = xyz.new_tensor([[930, 930, 320, 320]])
        image = torch.zeros((1, 640, 640, 3), dtype=torch.uint8, device="cuda")
        textured = overlay(view, xyz[None], camera, image)
        view.edgeflow.fill_(255)
        plain = overlay(view, xyz[None], camera, image)
        self.assertGreater(int((plain.float() - textured > 4).sum()), 1000)
        self.assertFalse(image.any())

    def test_masks(self):
        masks = region_masks()
        self.assertEqual([int(x.sum()) for x in masks.values()], [94, 635])
        self.assertFalse(np.logical_and(*masks.values()).any())
        self.assertTrue(np.logical_or(*masks.values()).all())
        self.assertEqual(int(neck_and_back_masks()[0].sum()), 69)

    def test_tracking_modes_and_output_ownership(self):
        cap = cv2.VideoCapture(os.environ["GNM_LIVE_TEST_VIDEO"])
        try:
            frames = [cap.read()[1] for _ in range(18)]
        finally:
            cap.release()
        self.assertIsNotNone(frames[-1])
        for mode in ("every", "first"):
            with HeadTracker(TrackerConfig(gmr_mode=mode)) as tracker:
                first = tracker.track(frames[0], 0)
                self.assertIsNotNone(first)
                self.assertEqual(tuple(first.vertices.shape), (17821, 3))
                self.assertEqual(first.identity.numel(), 253)
                self.assertEqual(first.expression.numel(), 383)
                self.assertEqual(tuple(first.observations.shape), (729, 2))
                self.assertEqual(tuple(first.pose.joint_rotvecs.shape), (4, 3))
                self.assertTrue(first.camera.fov_y_deg > 0)
                saved = first.vertices.clone()
                for i, bgr in enumerate(frames[1:], 1):
                    result = tracker.track(bgr, i / 30)
                    self.assertIsNotNone(result)
                    self.assertTrue(torch.equal(first.camera.values, result.camera.values))
                tracker._stream.pipeline.validate(len(frames))
                tracker.set_controls(smoothing=0.5, smooth_other=0.0)
                self.assertIsNone(tracker.track(np.zeros_like(frames[0]), 0.60))
                restarted = tracker.track(frames[0], 0.64)
                self.assertEqual(restarted.index, 0)
                self.assertTrue(torch.equal(first.vertices, saved))
                tracker.reset()
                self.assertEqual(tracker.track(frames[0], 0).index, 0)
