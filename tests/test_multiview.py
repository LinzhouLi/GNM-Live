"""Calibration, outlier rejection and optional local multiview integration tests."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from gnm_live.fitting.quality import ViewErrors, view_errors
from gnm_live.offline import Measurements, MultiviewFitter
from gnm_live.offline.measurements import epipolar_inliers, visible_box
from gnm_live.offline.sequence import keyframes
from scripts.offline.calibrated import Ava256, Nersemble, _video_frames, ava_views
from scripts.offline.images import Camera, near_black


class ViewTests(unittest.TestCase):
    def test_head_direction_changes_eligible_views(self):
        pose = np.eye(3, 4)
        pose[2, 3] = 1000
        centers = np.array([[0, 0, 2], [0, 0, 0], [0, 1, 1], [0.5, 0, 2]])
        self.assertEqual(
            ava_views(centers, pose, 1).tolist(),
            ["selected", "rear_or_steep", "rear_or_steep", "unselected"],
        )
        pose[:, [0, 2]] *= -1
        self.assertEqual(ava_views(centers, pose, 1)[1], "selected")

    def test_camera_convention(self):
        rt = np.eye(3, 4)
        rt[:, 3] = [0, 0, 1]
        cam = Camera("01", np.array([[400, 0, 50], [0, 500, 60], [0, 0, 1]]), rt)
        np.testing.assert_equal(cam.center, [0, 0, -1])
        np.testing.assert_equal(cam.packed()[9:], [0, 0, 1, 400, 500, 50, 60])

    def test_black_and_clipped(self):
        dark = np.full((128, 128, 3), 3, np.uint8)
        dark[0, 0] = 255
        self.assertTrue(near_black(dark))
        dark[32:96] = 60
        self.assertFalse(near_black(dark))
        self.assertTrue(visible_box(np.array([-5, 0, 80, 80]), 100, 100))
        self.assertFalse(visible_box(np.array([60, 0, 150, 80]), 100, 100))
        self.assertFalse(visible_box(np.array([0, -50, 90, 50]), 100, 100))

    @unittest.skipUnless(cv2.haveImageWriter(".avif"), "needs OpenCV AVIF encoding")
    def test_ava_black_frame_keeps_original_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "subject" / "decoder"
            (base / "head_pose").mkdir(parents=True)
            (base / "image").mkdir()
            (base / "frame_list.csv").write_text(
                "seg_id,frame_id\nhead,80\nhead,84\nhead,96\nother,99\n"
            )
            k = np.array([[8000.0, 0, 1320], [0, 8000.0, 2048], [0, 0, 1]])
            rt = np.diag([1.0, -1.0, -1.0, 1.0])
            rt[2, 3] = 1600
            row = dict(cameraId="42", K=k.T.tolist(), T=rt.T.tolist())
            (base / "camera_calibration.json").write_text(json.dumps({"KRT": [row]}))
            with (
                ZipFile(base / "head_pose/head_pose.zip", "w") as pose,
                ZipFile(base / "image/cam42.zip", "w") as frames,
            ):
                for frame, value in [(80, 70), (84, 3), (96, 85)]:
                    pose.writestr(f"{frame:06}.txt", "1 0 0 0\n0 1 0 0\n0 0 1 600\n")
                    image = np.full((96, 64, 3), value, np.uint8)
                    ok, data = cv2.imencode(".avif", image)
                    self.assertTrue(ok)
                    frames.writestr(f"cam42/{frame:06}.avif", data.tobytes())
            ava = Ava256(Path(folder), "subject", "head", slice(None), None, 16)
            self.assertEqual([int(ava.ids[i]) for i, _ in ava.images_for(0)], [80, 96])
            self.assertEqual(ava.status[:, 0].tolist(), ["ok", "black", "ok"])
            np.testing.assert_allclose(ava.cameras[0].packed()[11:], [1.6, 2000, 2000, 330, 512])

    def test_camera_cut_is_local_to_one_frame(self):
        cap = Mock()
        frames = [np.full((64, 64, 3), b, np.uint8) for b in [60, 60, 140, 62, 60, 60, 0]]
        cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
        mask = np.ones(len(frames), bool)
        mask[4] = False
        records = list(_video_frames(cap, np.arange(len(frames)), mask))
        self.assertEqual([i for i, _, _ in records], list(range(len(frames))))
        self.assertEqual(
            [r for _, r, _ in records], ["ok", "ok", "jump", "ok", "jump_mask", "ok", "black"]
        )

    def test_epipolar_consensus_rejects_foreign_landmarks(self):
        centers = np.array([[0, 0], [-0.2, 0], [0.2, 0], [0, 0.2], [0, -0.2]])
        xyz = np.random.default_rng(5).uniform(-0.1, 0.1, size=(729, 3))
        xyz[:, 2] += 1
        k = np.array([[900, 0, 300], [0, 910, 400], [0, 0, 1]])
        cameras, pixels = [], []
        for center in centers:
            rt = np.eye(3, 4)
            rt[:2, 3] = -center
            cameras.append(Camera("camera", k, rt).packed())
            uv = (xyz + rt[:, 3]) @ k.T
            pixels.append(uv[:, :2] / uv[:, 2:])
        pixels[4] = pixels[1]
        keep = epipolar_inliers(np.array(cameras), np.array(pixels), np.ones((5, 729)))
        self.assertEqual(keep.tolist(), [True, True, True, True, False])

    def test_reprojection_is_measured_per_camera(self):
        xy = torch.tensor([[[[0.0, 0.0], [100.0, 0.0]]]]).repeat(1, 3, 1, 1)
        obs = SimpleNamespace(
            pixels=xy, weights=torch.tensor([[[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]])
        )
        projected = xy.clone()
        projected[:, 1, :, 0] += 20
        errors = view_errors(projected, obs)
        self.assertEqual(errors.support.tolist(), [2, 2, 0])
        self.assertEqual(errors.mean_px.tolist(), [0.0, 20.0, 0.0])
        self.assertEqual(errors.inlier.tolist(), [True, False, False])

    def test_quality_roundtrip_including_invalid_and_boundary_views(self):
        pixels = torch.tensor([[[[0.0, 0.0], [100.0, 0.0], [0.0, 0.0]]]]).repeat(1, 2, 1, 1)
        weights = torch.tensor([[[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
        projected = pixels.clone()
        projected[0, 0, :, 1] += 4.5
        projected[:, :, 2] = torch.nan
        errors = view_errors(projected, SimpleNamespace(pixels=pixels, weights=weights))
        unpacked = ViewErrors.unpack(torch.cat(errors).double())
        self.assertEqual(unpacked.mean_px.tolist(), [4.5, 0.0])
        self.assertEqual(unpacked.inlier.tolist(), [False, False])
        self.assertEqual(unpacked.inlier.dtype, torch.bool)
        self.assertEqual(unpacked.support.tolist(), [2, 0])

    def test_keyframes_ignore_translation_and_unreliable_frames(self):
        points = np.zeros((4, 3, 3))
        points[1] += 10
        points[2, 0] += 1
        points[3, 0] += 100
        self.assertEqual(keyframes(points, np.array([8, 4, 4, 0]), 2).tolist(), [0, 2])


@unittest.skipUnless(os.getenv("GNM_LIVE_TEST_NERSEMBLE"), "requires a NeRSemble sequence and CUDA")
class NersembleTests(unittest.TestCase):
    @torch.no_grad()
    def test_calibrated_sequence(self):
        from gnm_live.inference.pipeline import Frontend
        from gnm_live.runtime import configure
        from scripts.offline.acquire import collect

        configure()
        sequence = Path(os.environ["GNM_LIVE_TEST_NERSEMBLE"]).resolve()
        subject = sequence.parent.parent
        data = Nersemble(subject.parent, subject.name, sequence.name, slice(0, 60, 5), None, 16)
        frontend = Frontend(data.width, data.height)
        measurements, *_ = collect(data, frontend, min_views=3, threads=3, preview_count=0)
        result = MultiviewFitter(measurements, 3).fit(10)

        np.testing.assert_array_equal(result["frame_ids"], data.ids)
        np.testing.assert_array_equal(result["camera_ids"], [c.name for c in data.cameras])
        calibration = np.array([c.packed() for c in data.cameras], dtype=np.float32)
        np.testing.assert_array_equal(result["cameras"], calibration)
        mask = result["frame_view_mask"]
        np.testing.assert_array_equal(mask, result["view_status"] == "ok")
        reliable = result["frame_reliable"]
        self.assertGreaterEqual(reliable.sum(), 2)
        np.testing.assert_array_equal(reliable, mask.sum(axis=1) >= 3)
        self.assertTrue(np.isfinite(result["dynamic"][reliable]).all())
        self.assertTrue(np.isfinite(result["error_px"][mask]).all())
        self.assertTrue(np.isfinite(result["identity"]).all())
        before, after = result["identity_cost"]
        self.assertLessEqual(after, before)


@unittest.skipUnless(
    os.getenv("GNM_LIVE_TEST_MULTIVIEW"), "requires local observations.npz and CUDA"
)
class FitTests(unittest.TestCase):
    def test_lost_frame_keeps_index_and_restarts(self):
        from gnm_live.runtime import configure

        configure()
        with np.load(os.environ["GNM_LIVE_TEST_MULTIVIEW"]) as archive:
            m = Measurements(**dict(archive))
        # Retain a few real time points, deliberately remove all views in the middle.
        ids = np.flatnonzero((m.status == "ok").sum(1) >= 6)[:5]
        self.assertEqual(len(ids), 5)
        for key in ("frame_ids", "status", "pixels", "weights", "identity", "seed", "confidence"):
            setattr(m, key, getattr(m, key)[ids])
        # Inject one inconsistent camera after the epipolar check to exercise
        # rejection and re-solving inside the optimizer as well.
        bad = np.flatnonzero(m.status[1] == "ok")[-1]
        m.pixels[1, bad, :, 0] += 80
        m.status[2] = "missing"
        m.weights[2] = 0
        result = MultiviewFitter(m, 3).fit(3)
        np.testing.assert_equal(result["frame_ids"], m.frame_ids)
        self.assertEqual(result["frame_reliable"].tolist(), [True, True, False, True, True])
        self.assertEqual(result["view_status"][1, bad], "reprojection")
        self.assertFalse(result["frame_view_mask"][1, bad])
        self.assertTrue(result["restarted"][3])
        self.assertFalse(result["frame_view_mask"][2].any())
        self.assertTrue(np.isnan(result["dynamic"][2]).all())
        self.assertTrue(np.isfinite(result["dynamic"][3]).all())
        self.assertNotIn(m.frame_ids[2], result["keyframe_ids"])

    @torch.no_grad()
    def test_blocked_system_matches_direct_evaluation_with_partial_tail(self):
        from gnm_live.fitting.blocks import BlockObjective
        from gnm_live.runtime import configure

        configure()
        with np.load(os.environ["GNM_LIVE_TEST_MULTIVIEW"]) as archive:
            m = Measurements(**dict(archive))
        ids = np.flatnonzero((m.status == "ok").sum(1) >= 3)[:5]
        for key in ("frame_ids", "status", "pixels", "weights", "identity", "seed", "confidence"):
            setattr(m, key, getattr(m, key)[ids])
        fitter = MultiviewFitter(m, 3)
        result = fitter.fit(3)
        # Perturb identity to exercise a nonzero shared prior as well.
        identity = torch.as_tensor(result["identity"], device="cuda") + 0.01
        canonical = fitter.head.canonical(identity)
        actions = torch.as_tensor(result["dynamic"], device="cuda")
        obs = fitter.observe(np.arange(len(ids)), result["frame_view_mask"])
        obs.weights[0, :2] = 0
        for linearize in (True, False):
            args = (canonical, actions, obs, obs.scale())
            direct = fitter.objective.evaluate(*args, linearize=linearize)
            blocked = BlockObjective(fitter.objective, block_size=2).evaluate(
                *args, linearize=linearize
            )
            torch.testing.assert_close(blocked.value, direct.value, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(blocked.pixels, direct.pixels)
            if linearize:
                for field in ("hessian", "gradient"):
                    a, b = getattr(blocked, field), getattr(direct, field)
                    self.assertLess(float((a - b).norm() / b.norm()), 1e-5)
