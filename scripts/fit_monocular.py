"""Schedule two-pass GNM fitting on local, prepared VFHQ clips."""

import argparse
import hashlib
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fit_multiview import schedule
from scripts.prepare_vfhq import INDEX, clips, selection


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    selection(p)
    p.add_argument("--output", type=Path, help="Separate directory for experiments")
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--keyframes", type=int, choices=(32, 64), default=32)
    p.add_argument("--decode-threads", type=int, default=3)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--previews", type=int, default=3)
    return p


def jobs(args):
    if min(args.gpus) < 0 or len(args.gpus) != len(set(args.gpus)):
        raise ValueError("Specify each GPU once with a nonnegative ID")
    if args.retries < 0 or not 1 <= args.decode_threads <= 16 or not 1 <= args.previews <= 16:
        raise ValueError("Invalid retries, threads or previews")
    tasks = {}
    for clip in clips(args):
        group, name = clip.parent.name, clip.name
        index = clip / INDEX
        # Report absent indexes per job so one failed conversion cannot block a batch.
        signature = hashlib.sha256(index.read_bytes()).hexdigest() if index.is_file() else None
        folder = args.output / group / name if args.output else clip / "GNM_tracking" / "v1"
        tasks[folder] = dict(
            version=1,
            dataset="vfhq",
            root=str(args.root.resolve()),
            subject=group,
            sequence=name,
            index_sha256=signature,
            keyframes=args.keyframes,
            previews=args.previews,
            min_views=1,
            frame_step=5,
        )
    if not any(job["index_sha256"] for job in tasks.values()):
        raise ValueError("Run prepare_vfhq.py first for the selected clips")
    return tasks


def worker_factory():
    # The scheduler sets CUDA_VISIBLE_DEVICES before importing the GPU stack.
    from scripts.monocular_worker import MonocularWorker

    return MonocularWorker()


def main():
    p = parser()
    args = p.parse_args()
    try:
        return schedule(jobs(args), args, worker_factory)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
