"""Exercise the local receiver without an SSH server or dataset."""

import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if sys.platform.startswith("linux"):
    from scripts.sync_vfhq import Copy, receive


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("tar"), "Linux tar")
class CopyTests(unittest.TestCase):
    def test_restart_after_incomplete_group_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            args = SimpleNamespace(
                source=str(root / "source"),
                dest=root / "target",
                state=root / "logs",
                host="unused",
                retries=0,
            )
            src = Path(args.source)
            folder = Path("group100/Clip+same")
            (src / folder).mkdir(parents=True)
            args.dest.mkdir()
            args.state.mkdir()
            (src / "notes.txt").write_bytes(b"notes")
            (src / folder / "frame1.png").write_bytes(b"original")
            (src / folder / "frame2.png").write_bytes(b"other")

            def local_run():
                copy = Copy(args)
                copy.ssh = ["bash", "-c"]
                copy.run(args)
                return copy

            self.assertEqual(local_run().copied, 18)
            self.assertEqual(local_run().copied, 0)
            dest = args.dest / folder
            # Simulate an interrupted unit. Only the absent member needs a transfer.
            (args.state / "group100.ok").unlink()
            (dest / "frame2.png").rename(dest / ".frame2.png.vf-part")
            self.assertEqual(local_run().copied, 5)
            self.assertFalse((dest / ".frame2.png.vf-part").exists())
            (dest / "frame1.png").write_bytes(b"damaged!")
            self.assertEqual(local_run().copied, 8)
            self.assertEqual((dest / "frame1.png").read_bytes(), b"original")
            self.assertEqual((args.dest / "notes.txt").read_bytes(), b"notes")
            status = json.loads((args.state / "progress.json").read_text())
            self.assertEqual(status["files_verified"], 3)
            self.assertEqual(status["status"], "complete")

    def test_bad_contents_never_published(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d).resolve()
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as archive:
                entry = tarfile.TarInfo("x")
                entry.size = 3
                archive.addfile(entry, io.BytesIO(b"bad"))
            buf.seek(0)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                receive(buf, folder, {"x": [3, hashlib.sha256(b"abc").hexdigest()]}, self.fail)
            self.assertFalse((folder / "x").exists())
