"""Numerical contracts that need neither CUDA nor trained weights."""

import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from gnm_live import CameraIntrinsics, TrackerConfig
from gnm_live.fitting.calibration import reduce_focal
from gnm_live.fitting.linear_system import damped, solve
from gnm_live.fitting.normal_equations import translation_precision
from gnm_live.fitting.objective import Linearization
from gnm_live.geometry.observations import pinhole
from gnm_live.inference.pipeline import landmark_confidence
from gnm_live.inference.preprocessing import camera_matrix, extract_crop
from gnm_live.layout import DYNAMIC, EXPRESSIONS, IDENTITY, TRANSLATION
from gnm_live.tracking.filtering import transport
from gnm_live.tracking.keyframes import Keyframes
from gnm_live.tracking.state import Tracker
from gnm_live.tracking.stream import Stream
from gnm_live.tuning import DEFAULTS, Tuning, validated


class GeometryTests(unittest.TestCase):
    def test_cameras(self):
        gmr = camera_matrix(640, 480, gmr=True)
        self.assertAlmostEqual(float(gmr[0, 0]), 400 * math.sqrt(3), places=4)
        initial = pinhole(torch.tensor(camera_matrix(640, 480, gmr=False)))[0]
        torch.testing.assert_close(initial[:9], torch.eye(3).flatten())
        torch.testing.assert_close(initial[9:12], torch.zeros(3))
        self.assertEqual(initial[12:].tolist(), [640, 640, 320, 240])
        self.assertAlmostEqual(
            CameraIntrinsics(initial[12:], 640, 480).fov_y_deg, 41.11209, places=4
        )

    def test_square_crop_keeps_out_of_image_padding(self):
        image = np.full((80, 100, 3), [5, 45, 90], np.uint8)
        for gmr, side in [(True, 252), (False, 448)]:
            pixels, transform = extract_crop(image, np.array([-20, 0, 60, 80], np.float32), gmr=gmr)
            self.assertEqual(pixels.shape, (side, side, 3))
            self.assertFalse(pixels[side // 2, 0].any())
            self.assertEqual(pixels[side // 2, side // 2].tolist(), [90, 45, 5])
            np.testing.assert_allclose(transform @ [20, 40, 1], [side / 2] * 2, atol=2e-5)

    def test_scalar_focal_reduction(self):
        n = DYNAMIC + IDENTITY + 2
        matrix = torch.eye(n)
        matrix[-2, -1] = matrix[-1, -2] = 0.25
        matrix[0, -1] = matrix[-1, 0] = 2
        gradient = torch.arange(n, dtype=torch.float32)
        system = Linearization(torch.tensor(0.0), matrix[None], gradient[None], None, None)
        reduced = reduce_focal(system, torch.ones(2))
        self.assertEqual(reduced.hessian.shape, (1, n - 1, n - 1))
        self.assertEqual(float(reduced.hessian[0, -1, -1]), 2.5)
        self.assertEqual(float(reduced.hessian[0, 0, -1]), 2.0)
        self.assertEqual(float(reduced.gradient[0, -1]), 2 * n - 3)

    def test_keyframe_schur_solution(self):
        # Two local action vectors share one scalar. Compare to a joint dense solve.
        n = DYNAMIC
        rng = torch.Generator().manual_seed(17)
        matrix = torch.eye(n + 1, dtype=torch.float64).repeat(2, 1, 1)
        matrix[:, 0, -1] = matrix[:, -1, 0] = torch.tensor([0.2, -0.4])
        gradient = torch.rand(2, n + 1, generator=rng, dtype=torch.float64)
        system = Linearization(torch.zeros(()), matrix, gradient, None, None)
        delta, shared, predicted, valid = solve(system, 0.03)
        whole = torch.eye(2 * n + 1, dtype=torch.float64)
        whole[-1, -1] = 2
        whole[-1, 0] = whole[0, -1] = matrix[0, 0, -1]
        whole[-1, n] = whole[n, -1] = matrix[1, 0, -1]
        rhs = -torch.cat((gradient[:, :n].flatten(), gradient[:, n:].sum(0)))
        expected = torch.linalg.solve(damped(whole, 0.03)[0], rhs)
        self.assertTrue(valid and predicted > 0)
        torch.testing.assert_close(torch.cat((delta.flatten(), shared)), expected)

    def test_radial_motion_releases_translation(self):
        points = torch.tensor([[[[-50.0, -50.0], [50.0, -50.0], [0.0, 50.0]]]])
        scale = torch.ones(1, 1, 3) / math.sqrt(3)
        previous = torch.zeros(2, DYNAMIC)
        previous[-1, -1] = 0.6
        cap = torch.tensor(5000.0)
        moving = translation_precision(points, points * 0.85, scale, previous, cap)
        shifted = translation_precision(points, points + 5, scale, previous, cap)
        self.assertLess(float(moving), float(shifted) * 0.1)
        self.assertEqual(shifted, cap)


class PolicyTests(unittest.TestCase):
    def test_confidence_uses_absolute_crop_uncertainty_and_image_bounds(self):
        variance = torch.tensor([1, 4, 0.2, 81, float("nan"), -1, float("inf"), 100])
        weights = torch.ones(8)
        weights[2] = 0
        self.assertEqual(landmark_confidence(variance, weights).item(), 0.25)
        self.assertEqual(landmark_confidence(variance, weights * 10).item(), 0.25)

    def test_absolute_weights_update_existing_buffers(self):
        head = SimpleNamespace(
            rotation_weights=torch.empty(4),
            loss_weights={
                "sticky_lips": 0.001,
                "eyeball_contact": 1e5,
                "eyeball_intersection": 1e5,
                "upper_teeth_intersection": 1e8,
                "lower_teeth_intersection": 1e8,
                "tongue_tip_intersection": 1e5,
                "tongue_middle_intersection": 1e5,
                "tongue_back_intersection": 1e5,
            },
        )
        tuning = Tuning(head, torch.ones(IDENTITY))
        velocity = tuning["velocity"]
        teeth = tuning.contact("upper_teeth_intersection")
        self.assertEqual((velocity.item(), teeth.item()), (50000, 1))
        tuning.apply(dict(DEFAULTS, velocity=12345, teeth=25000000, eye_orientation=0.2))
        self.assertEqual((velocity.item(), teeth.item()), (12345, 0.5))
        torch.testing.assert_close(head.rotation_weights, torch.tensor([10, 10, 0.2, 0.2]))

    def test_defaults_and_rejection(self):
        cfg = TrackerConfig()
        self.assertEqual(cfg.controls(), DEFAULTS)
        self.assertEqual((cfg.neck_smoothing, cfg.other_smoothing), (0.9, 0.3))
        self.assertEqual((cfg.keyframe_capacity, cfg.pose_separation_deg), (9, 10))
        for bad in [True, -1, 1, float("nan")]:
            with self.assertRaises(ValueError):
                validated(dict(DEFAULTS, smoothing=bad))
        for bad_config in [
            dict(keyframe_capacity=13),
            dict(pose_separation_deg=0),
            dict(gmr_mode="unknown"),
        ]:
            with self.assertRaises(ValueError):
                TrackerConfig(**bad_config)

    def test_gmr_seeds_only_expression(self):
        tracker = Tracker(None)
        tracker.previous = torch.arange(DYNAMIC).float()[None]
        motion = torch.full((1, TRANSLATION.start), -1.0)
        seed = tracker.tracking_initial(motion)
        self.assertTrue((seed[0, :EXPRESSIONS] == -1).all())
        torch.testing.assert_close(seed[0, EXPRESSIONS:], tracker.previous[0, EXPRESSIONS:])
        self.assertIs(tracker.tracking_initial(None), tracker.previous)

    def test_keyframe_coverage_and_freeze(self):
        pool = Keyframes(capacity=2)

        def offer(index, angle):
            a = math.radians(angle)
            r = torch.eye(3).repeat(1, 4, 1, 1)
            r[0, 1, :, 2] = torch.tensor([math.sin(a), 0.0, math.cos(a)])
            return pool.offer(index, None, SimpleNamespace(rotations=r, dynamic=None), index * 0.2)

        self.assertTrue(offer(0, 0))
        self.assertFalse(offer(500, 8))
        self.assertTrue(offer(501, 11))
        self.assertEqual(pool.remaining, 3)
        pool.remaining = 0
        self.assertFalse(offer(503, 60))
        self.assertEqual([k.frame for k in pool.frames], [0, 501])

    def test_filter_tracks_global_motion_and_damps_local_noise(self):
        old = torch.arange(40, dtype=torch.float32).reshape(20, 2) * 4
        raw = old + torch.tensor([9.0, -5.0])
        weights = torch.ones(20)
        anchors = torch.arange(20) < 16
        target = ~anchors

        def filtered():
            return transport(
                raw, weights, old, torch.ones(20), old, anchors, target, torch.full((20,), 0.9)
            )

        torch.testing.assert_close(filtered(), raw)
        raw[-1, 0] += 1
        self.assertLess(float(filtered()[-1, 0]), float(raw[-1, 0]) - 0.5)
        weights[-1] = 0
        torch.testing.assert_close(filtered()[-1], raw[-1])
        weights[:5] = 0
        torch.testing.assert_close(filtered(), raw)

    def test_capture_gaps_and_resolution_change(self):
        class Fake:
            width = height = index = 0
            starts = 0

            def start_session(self, w, h, mode):
                self.width, self.height, self.index = w, h, 0
                self.starts += 1

            def step(self, bgr, t):
                self.index += 1
                return self.index

        pipe = Fake()
        stream = Stream(pipe, "every")
        image = np.ones((20, 24, 3), np.uint8)
        self.assertEqual([stream.step(image, t) for t in (0, 0.03, 0.06, 0.4)], [1, 2, 3, 1])
        self.assertEqual(stream.step(image[:-1], 0.43), 1)
        with self.assertRaises(ValueError):
            stream.step(image, 0.43)
        self.assertEqual(pipe.starts, 3)
