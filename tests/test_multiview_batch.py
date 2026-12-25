"""Contracts for the local asynchronous dataset runner."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from scripts.fit_multiview import jobs, parser
from scripts.offline.acquire import decoded
from scripts.offline.export import MISSING, decode_xy, encode_xy, project
from scripts.offline.schedule import complete


class BatchTests(unittest.TestCase):
    def test_subject_outputs_match_for_manifest_and_single_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "list.csv"
            manifest.write_text("dataset,subject,sequence\nnersemble,017,FREE\nava256,xyz,jaw\n")
            args = parser().parse_args(["--manifest", str(manifest), "--root", d])
            with self.assertRaises(FileNotFoundError):
                jobs(args)
            expected = {}
            for dataset, subject, seq in (("nersemble", "017", "FREE"), ("ava256", "xyz", "jaw")):
                person = root / dataset / subject
                person.mkdir(parents=True)
                single = parser().parse_args(
                    [
                        "--dataset",
                        dataset,
                        "--root",
                        str(person.parent),
                        "--subject",
                        subject,
                        "--sequence",
                        seq,
                    ]
                )
                folder = person / "GNM_tracking" / "v1" / seq
                tasks = jobs(single)
                self.assertEqual(list(tasks), [folder])
                expected.update(tasks)
            self.assertEqual(jobs(args), expected)
            self.assertFalse(any(root.glob("*/*/GNM_tracking")))

    def test_manifest_keeps_subject_ids_and_deduplicates_before_limit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "list.csv"
            manifest.write_text(
                "dataset,subject,sequence\nnersemble,017,FREE\nnersemble,017,FREE\nava256,xyz,jaw\n"
            )
            args = parser().parse_args(["--manifest", str(manifest), "--root", d, "--output", d])
            tasks = jobs(args)
            self.assertEqual(len(tasks), 2)
            config = tasks[root / "nersemble/017/FREE"]
            self.assertEqual(config["subject"], "017")
            self.assertEqual(config["keyframes"], 32)
            self.assertEqual(Path(config["root"]), (root / "nersemble").resolve())
            self.assertEqual(config["stride"], 5)
            self.assertEqual(tasks[root / "ava256/xyz/jaw"]["stride"], 1)
            args.stride = 1
            self.assertEqual([job["stride"] for job in jobs(args).values()], [1, 1])
            args.limit = 1
            self.assertEqual(len(jobs(args)), 1)

    def test_single_dataset_stride_defaults_and_override(self):
        for name, step in (("nersemble", 5), ("ava256", 1)):
            args = parser().parse_args(
                [
                    "--dataset",
                    name,
                    "--root",
                    "/data",
                    "--subject",
                    "007",
                    "--sequence",
                    "sample",
                    "--output",
                    "output",
                ]
            )
            self.assertEqual(next(iter(jobs(args).values()))["stride"], step)
            args.stride = 3
            self.assertEqual(next(iter(jobs(args).values()))["stride"], 3)
            args.stride = 0
            with self.assertRaises(ValueError):
                jobs(args)

    def test_resume_requires_matching_config_and_complete_files(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            config = {"keyframes": 32}
            self.assertFalse(complete(folder, config))
            files = {"tracking_results.npz": 10, "preview_000012.jpg": 2}
            (folder / "summary.json").write_text(json.dumps(dict(config=config, files=files)))
            self.assertFalse(complete(folder, config))
            for name, size in files.items():
                (folder / name).write_bytes(bytes(size))
            self.assertTrue(complete(folder, config))
            with self.assertRaises(ValueError):
                complete(folder, {"keyframes": 64})
            (folder / "tracking_results.npz").write_bytes(b"x")
            self.assertFalse(complete(folder, config))

    def test_async_decoders_preserve_indices_and_close_on_early_exit(self):
        class Data:
            cameras = range(5)

            def images_for(self, j):
                for i in range(100):
                    yield i, j * 100 + i

        values = sorted(decoded(Data(), 3))
        self.assertEqual(values, [(i, j, 100 * j + i) for i in range(100) for j in range(5)])
        with closing(decoded(Data(), 2)) as items:
            self.assertIsNotNone(next(items))

    def test_decoder_failure_reaches_consumer(self):
        class Data:
            cameras = range(3)

            def images_for(self, j):
                yield 0, j
                raise OSError("camera decode failed")

        with self.assertRaisesRegex(OSError, "camera decode"):
            list(decoded(Data(), 2))

    def test_extreme_projection_cannot_wrap_or_discard_other_points(self):
        xy = np.array([[3000.0, 1.0], [-20.1, 30.2]])
        decoded_xy = decode_xy(encode_xy(xy, np.ones(2, dtype=bool)))
        self.assertTrue(np.isnan(decoded_xy[0]).all())
        np.testing.assert_allclose(xy[1], decoded_xy[1], atol=1 / 32)

    def test_projection_uses_world_extrinsics_and_keeps_off_image_points(self):
        cameras = np.zeros((2, 16), np.float32)
        cameras[:, :9] = np.eye(3).flatten()
        cameras[:, 12:] = [100, 100, 50, 50]
        cameras[1, 9] = 1.0
        points = np.array(
            [[[0.0, 0.0, 1.0], [-1.03, 0.0, 1.0]], [[0.0, 0.0, -1.0], [1, 0, -2]]], np.float32
        )
        xy, valid = project(points, cameras)
        self.assertEqual(valid.tolist(), [[True, True], [False, False]])
        np.testing.assert_allclose(xy[0, 1, 0], [150, 50])
        self.assertLess(xy[0, 0, 1, 0], 0)
        encoded = encode_xy(xy, valid[..., None])
        self.assertTrue((encoded[1] == MISSING).all())
        self.assertTrue(np.isnan(decode_xy(encoded[1])).all())
        np.testing.assert_allclose(decode_xy(encoded[0]), xy[0], atol=1 / 32)
