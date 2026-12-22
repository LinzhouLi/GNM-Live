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

from gnm_live.fitting.calibration import reduce_focal
from gnm_live.fitting.objective import Linearization
from gnm_live.geometry.observations import Observations
from gnm_live.layout import DYNAMIC, IDENTITY
from gnm_live.monocular import MonocularFitter
from gnm_live.multiview.fit import Fitter
from gnm_live.multiview.joint import BlockObjective
from gnm_live.multiview.observations import Measurements
from scripts.fit_monocular import jobs, parser
from scripts.monocular_worker import Clip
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
        fitter = object.__new__(MonocularFitter)
        fitter.data = SimpleNamespace(frame_ids=np.array([5, 10]))
        fitter.cameras = torch.ones(1, 16)
        fitter.frame_step = 5
        fitter.register = Mock(return_value=(0, SimpleNamespace(canonical="first", dynamic=None)))
        first = SimpleNamespace(mask=np.ones((2, 1), bool), errors=np.zeros((2, 1)))

        def track(*args, **kwargs):
            fitter.loop = Mock()
            return first

        fitter.track = Mock(side_effect=track)
        fitter.refine_camera = Mock(return_value=("second", np.array([0, 1]), "refined"))
        fitter.result = Mock(return_value={})
        result = fitter.fit(32)
        self.assertEqual(fitter.track.call_count, 2)
        self.assertEqual(fitter.track.call_args_list[0].args, ("first",))
        self.assertEqual(fitter.track.call_args_list[1].args, ("second", first))
        fitter.refine_camera.assert_called_once_with("first", first, 32)
        self.assertEqual(result["initial_frame_id"], 5)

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
        from gnm_live.pipeline import configure

        configure()
        with np.load(os.environ["GNM_LIVE_TEST_MULTIVIEW"]) as a:
            m = Measurements(**dict(a))
        ids = np.flatnonzero((m.status == "ok").sum(1) >= 3)[:5]
        for key in ("frame_ids", "status", "pixels", "weights", "identity", "seed", "confidence"):
            setattr(m, key, getattr(m, key)[ids])
        fitter = Fitter(m, 3)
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
