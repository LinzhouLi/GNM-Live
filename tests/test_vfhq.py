"""Offline VFHQ conversion, frame indexing and two-pass calibration contracts."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import torch

from gnm_live.fitting.blocks import BlockObjective
from gnm_live.fitting.calibration import reduce_focal
from gnm_live.fitting.objective import Linearization
from gnm_live.geometry.observations import Observations
from gnm_live.layout import DYNAMIC, IDENTITY
from gnm_live.offline import Measurements, MonocularFitter, MultiviewFitter
from gnm_live.offline.sequence import Refinement
from scripts.fit_monocular import jobs, parser
from scripts.offline.vfhq import Clip
from scripts.prepare_vfhq import convert


class VFHQTests(unittest.TestCase):
    def test_gap_soft_mask_and_reference_independence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "pilot.csv"
            manifest.write_text("relative_path\ngroup100/Clip+same\ngroup103/Clip+same\n")
            rgb = np.full((32, 48, 4), 110, np.uint8)
            rgb[:, :, 3] = np.arange(48) * 5
            for group in ("group100", "group103"):
                clip = root / group / "Clip+same"
                clip.mkdir(parents=True)
                for n in (5, 10, 30):
                    self.assertTrue(cv2.imwrite(str(clip / f"{n:08}.png"), rgb))
                self.assertEqual(convert(clip), (3, False))
                self.assertEqual(convert(clip), (3, True))
                mask = clip / "masks/00000005.png"
                np.testing.assert_equal(cv2.imread(str(mask), cv2.IMREAD_UNCHANGED), rgb[:, :, 3])
                mask.write_bytes(b"broken")
                self.assertEqual(convert(clip), (3, False))
                np.testing.assert_equal(cv2.imread(str(mask), cv2.IMREAD_UNCHANGED), rgb[:, :, 3])
                cv2.imwrite(str(clip / "00000020.png"), rgb[:, :, :3])
                self.assertEqual(convert(clip), (3, False))
            args = parser().parse_args(["--root", d, "--manifest", str(manifest), "--gpus", "2"])
            tasks = jobs(args)
            self.assertEqual(len(tasks), 2)
            for out, cfg in tasks.items():
                person = out.parents[1]
                self.assertEqual(out, root / cfg["subject"] / "Clip+same/GNM_tracking/v1")
                (person / "tracking.npz").write_bytes(b"invalid archive")
                data = Clip(SimpleNamespace(**cfg), 2)
                self.assertEqual(data.ids.tolist(), [5, 10, 20, 30])
                self.assertEqual(data.cameras[0].packed()[12:].tolist(), [48, 48, 24, 16])
                # The RGB channels are preserved even at alpha=0.
                (person / "images/00000010.jpg").write_bytes(b"bad")
                items = list(data.images_for(0))
                self.assertEqual([i for i, _ in items], [0, 3])
                self.assertEqual(
                    data.status[:, 0].tolist(), ["ok", "decode", "invalid_source", "ok"]
                )
                self.assertGreater(items[0][1][0, 0].min(), 100)

    def test_no_artificial_alpha(self):
        with tempfile.TemporaryDirectory() as d:
            cv2.imwrite(str(Path(d) / "00000005.png"), np.zeros((32, 48, 3), np.uint8))
            with self.assertRaisesRegex(ValueError, "RGBA"):
                convert(Path(d))
            self.assertFalse((Path(d) / "frames.json").exists())

    def test_two_pass_contract(self):
        self.check_two_pass(MonocularFitter, 1)
        self.check_two_pass(MultiviewFitter, 3)

    def check_two_pass(self, fitter_type, views):
        data = SimpleNamespace(
            cameras=np.ones((views, 16), np.float32),
            status=np.full((2, views), "ok"),
        )
        head = SimpleNamespace(landmarks=torch.arange(729))
        fitter = fitter_type(data, head=head) if views == 1 else fitter_type(data, 3, head=head)
        anchor = (0, "pose") if views == 1 else None
        fitter.initialize = Mock(return_value=("first", anchor))
        first = SimpleNamespace(mask=np.ones((2, views), bool))
        update = Refinement("second", np.array([0, 1]), realign=views == 1)
        loop = Mock()

        def track(*args, **kwargs):
            if args[0] == "first":
                fitter.loop = loop
            else:
                loop.reset.assert_called_once()
            return first

        fitter.track = Mock(side_effect=track)
        fitter.refine = Mock(return_value=update)
        fitter.result = Mock(return_value={})
        fitter.fit(32)
        self.assertEqual(fitter.track.call_count, 2)
        self.assertEqual(fitter.track.call_args_list[0].kwargs, {"anchor": anchor})
        fitter.track.assert_called_with("second", first, realign=views == 1)
        fitter.refine.assert_called_once_with("first", first, 32)

    def test_monocular_keeps_initial_calibration_on_failure(self):
        data = SimpleNamespace(
            cameras=np.ones((1, 16)), status=np.full((2, 1), "ok"), confidence=np.ones((2, 1))
        )
        first = SimpleNamespace(mask=np.ones((2, 1), bool), errors=np.zeros((2, 1)))
        fitter = MonocularFitter(data, head=SimpleNamespace(landmarks=torch.arange(729)))
        fitter.cameras = torch.ones(1, 16)
        fitter.initial_frame_id = 5
        fitter.select_keys = Mock(return_value=np.array([0]))
        fitter.joint_fit = Mock()
        update = fitter.refine("original", first, 32)
        fitter.joint_fit.assert_not_called()
        self.assertEqual(update.metadata["calibration_status"], "single_frame")
        fitter.select_keys.return_value = np.array([0, 1])
        for cost, reason in [(np.nan, "nonfinite"), (1.0, "no_improvement")]:
            fitter.joint_fit.return_value = SimpleNamespace(initial_cost=1.0, cost=cost, accepted=0)
            update = fitter.refine("original", first, 32)
            self.assertEqual(update.metadata["calibration_status"], reason)
            self.assertEqual(update.metadata["initial_frame_id"], 5)
            self.assertEqual(update.shape, "original")
            self.assertFalse(update.realign)

    def test_pose_propagation_resets_at_source_gaps(self):
        data = SimpleNamespace(
            frame_ids=np.array([0, 5, 15, 20, 25, 30]),
            status=np.array([["ok"], ["ok"], ["ok"], ["missing"], ["ok"], ["ok"]]),
            cameras=np.ones((1, 16)),
            seed=np.zeros((6, DYNAMIC), np.float32),
        )
        fitter = MonocularFitter(
            data, head=SimpleNamespace(landmarks=torch.arange(729)), frame_step=5
        )
        fitter.observe = Mock()
        fitter._align = Mock(return_value=torch.zeros(1, DYNAMIC))
        fitter.solve = Mock(return_value=(torch.ones(1, DYNAMIC), np.zeros(1), np.ones(1, bool)))
        first = fitter.track(None)
        self.assertEqual(first.restarted.tolist(), [True, False, True, False, True, False])
        self.assertTrue(np.isnan(first.dynamic[3]).all())
        second = fitter.track(None, first)
        self.assertFalse(second.restarted.any())
        np.testing.assert_array_equal(first.mask, second.mask)

    def test_batched_focal_projection(self):
        n = DYNAMIC + IDENTITY + 2
        g = torch.Generator().manual_seed(26)
        j = torch.randn(3, 9, n, generator=g, dtype=torch.float64)
        r = torch.randn(3, 9, 1, generator=g, dtype=torch.float64)
        system = Linearization(torch.tensor(0.0), j.mT @ j, (j.mT @ r).squeeze(-1), None, None)
        reduced = reduce_focal(system, j.new_ones(2))
        expected = torch.cat([j[:, :, :-2], j[:, :, -2:].sum(2, keepdim=True)], dim=2)
        torch.testing.assert_close(reduced.hessian, expected.mT @ expected)
        torch.testing.assert_close(reduced.gradient, (expected.mT @ r).squeeze(-1))


@unittest.skipUnless(os.getenv("GNM_LIVE_TEST_MULTIVIEW"), "requires CUDA and local observations")
class FocalBlocks(unittest.TestCase):
    @torch.no_grad()
    def test_focal_blocks_and_remainder(self):
        from gnm_live.runtime import configure

        configure()
        with np.load(os.environ["GNM_LIVE_TEST_MULTIVIEW"]) as a:
            m = Measurements(**dict(a))
        ids = np.flatnonzero((m.status == "ok").sum(1) >= 3)[:5]
        for key in ("frame_ids", "status", "pixels", "weights", "identity", "seed", "confidence"):
            setattr(m, key, getattr(m, key)[ids])
        fitter = MultiviewFitter(m, 3)
        fit = fitter.fit(3)
        obs = fitter.observe(np.arange(len(ids)), fit["frame_view_mask"])
        view = obs.weights.sum((0, 2)).argmax().item()
        obs = Observations(
            obs.pixels[:, view : view + 1].contiguous(),
            obs.weights[:, view : view + 1].contiguous(),
            obs.cameras[view : view + 1],
        )
        shape = fitter.head.canonical(torch.as_tensor(fit["identity"], device="cuda") + 0.01)
        actions = torch.as_tensor(fit["dynamic"], device="cuda")
        args = (shape, actions, obs, obs.scale())
        for linearize in (True, False):
            direct = fitter.objective.evaluate(*args, fit_focal=True, linearize=linearize)
            blocked = BlockObjective(fitter.objective, 2).evaluate(
                *args, fit_focal=True, linearize=linearize
            )
            torch.testing.assert_close(direct.value, blocked.value, atol=1e-5, rtol=1e-5)
            if linearize:
                for field in ("hessian", "gradient"):
                    a, b = getattr(direct, field), getattr(blocked, field)
                    self.assertEqual(b.shape[-1], DYNAMIC + IDENTITY + 2)
                    self.assertLess(float((a - b).norm() / a.norm()), 1e-5)
                    torch.testing.assert_close(a[..., -2:], b[..., -2:], rtol=1e-4, atol=1e-5)
