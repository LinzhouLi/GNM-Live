"""Schedule calibrated sequences on one persistent process per GPU."""

import argparse
import csv
import json
import multiprocessing
import os
import sys
import tempfile
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from time import perf_counter

DEFAULT_STRIDES = {"nersemble": 5, "ava256": 1}
DATASETS = tuple(DEFAULT_STRIDES)
_worker = None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="CSV with dataset,subject,sequence columns")
    source.add_argument("--dataset", choices=DATASETS)
    p.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Dataset directory, or parent of both datasets with --manifest",
    )
    p.add_argument("--subject")
    p.add_argument("--sequence")
    p.add_argument(
        "--output",
        type=Path,
        help="Separate output root. Defaults to <subject>/GNM_tracking/v1/<sequence>/",
    )
    p.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--decode-threads", type=int, default=3, help="Camera readers per GPU")
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--limit", type=int, help="Take the first N sequences before resume checks")
    p.add_argument("--start", type=int, default=0)
    p.add_argument(
        "--stride",
        type=int,
        help="Override sampling for all sequences (defaults: NeRSemble 5, Ava256 1)",
    )
    p.add_argument("--frames", type=int)
    p.add_argument("--min-views", type=int, default=3)
    p.add_argument("--max-views", type=int, default=16)
    p.add_argument("--cameras", nargs="+")
    p.add_argument("--keyframes", type=int, default=32, choices=(32, 64))
    p.add_argument("--previews", type=int, default=3, help="Sampled JPEG sheets per sequence")
    return p


def sequences(args):
    if args.manifest:
        if args.subject or args.sequence:
            raise ValueError("Select subjects and sequences in the CSV when using --manifest")
        with args.manifest.open(newline="") as f:
            for row in csv.DictReader(f):
                yield row["dataset"], row["subject"], row["sequence"]
        return
    subjects = [args.root / args.subject] if args.subject else sorted(args.root.iterdir())
    for subject in subjects:
        if args.sequence:
            if not args.subject:
                raise ValueError("--sequence requires --subject")
            yield args.dataset, subject.name, args.sequence
        elif args.dataset == "nersemble":
            for seq in sorted((subject / "sequences").glob("*/images")):
                if "BACKGROUND" not in seq.parent.name.upper() and any(seq.glob("cam_*_s.mp4")):
                    yield args.dataset, subject.name, seq.parent.name
        else:
            frames = subject / "decoder/frame_list.csv"
            if frames.is_file():
                with frames.open(newline="") as f:
                    for seq in dict.fromkeys(row["seg_id"] for row in csv.DictReader(f)):
                        yield args.dataset, subject.name, seq


def jobs(args):
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        raise ValueError("Specify each GPU once with a nonnegative ID")
    if (
        args.retries < 0
        or args.start < 0
        or not 1 <= args.decode_threads <= 16
        or not 1 <= args.previews <= 16
        or not 3 <= args.min_views <= args.max_views
        or any(n is not None and n < 1 for n in [args.limit, args.frames, args.stride])
    ):
        raise ValueError("Invalid limits, stride, camera counts, decode threads or previews")
    fields = (
        "start",
        "frames",
        "min_views",
        "max_views",
        "cameras",
        "keyframes",
        "previews",
    )
    tasks = {}
    for name, subject, seq in sequences(args):
        if name not in DATASETS or any(
            not v or Path(v).name != v or v in (".", "..") for v in (subject, seq)
        ):
            raise ValueError(f"Invalid task {(name, subject, seq)}")
        root = args.root / name if args.manifest else args.root
        config = dict(
            version=1,
            dataset=name,
            subject=subject,
            sequence=seq,
            root=str(root.resolve()),
            stride=DEFAULT_STRIDES[name] if args.stride is None else args.stride,
        )
        config.update({k: getattr(args, k) for k in fields})
        if args.output is None:
            subject_dir = root / subject
            if not subject_dir.is_dir():
                raise FileNotFoundError(f"Missing subject directory {subject_dir}")
            folder = subject_dir / "GNM_tracking" / "v1" / seq
        else:
            folder = args.output / name / subject / seq
        tasks[folder] = config
        if len(tasks) == args.limit:
            break
    if not tasks:
        raise ValueError("No sequences selected")
    return tasks


def complete(folder, config):
    """Only the last atomic summary publication commits a matching set of files."""
    path = folder / "summary.json"
    if not path.is_file():
        return False
    try:
        summary = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    if summary.get("config") != config:
        raise ValueError(f"Settings differ in {folder}. Choose another output directory")
    files = summary.get("files", {})
    return (
        "tracking_results.npz" in files
        and any(k.endswith(".jpg") for k in files)
        and all(
            (folder / k).is_file() and (folder / k).stat().st_size == size > 0
            for k, size in files.items()
        )
    )


def process(gpu, folder, config, threads, worker_factory=None):
    global _worker
    if _worker is None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if worker_factory is not None:
            _worker = worker_factory()
        else:
            if __package__:
                from .multiview.worker import Worker
            else:
                from multiview.worker import Worker
            _worker = Worker()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=folder, prefix=".working-") as work:
            tmp = Path(work)
            summary = _worker.run(config, tmp, threads)
            for name in summary["files"]:
                (tmp / name).replace(folder / name)
            (tmp / "summary.json").replace(folder / "summary.json")
            return summary
    finally:
        _worker.release()


def schedule(tasks, args, worker_factory=None):
    # A one-slot pool per GPU pins the model and CUDA context to its device.
    pending = deque((folder, 0) for folder, config in tasks.items() if not complete(folder, config))
    skipped = len(tasks) - len(pending)
    print(f"{len(tasks)} sequences, {skipped} complete, {len(pending)} pending", flush=True)
    if not pending:
        return 0
    started = perf_counter()
    ctx = multiprocessing.get_context("spawn")
    pools = {}
    running = {}
    failed = []
    frames = 0

    def submit(gpu):
        if not pending:
            return
        if gpu not in pools:
            pools[gpu] = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
        folder, attempt = pending.popleft()
        job = pools[gpu].submit(
            process, gpu, folder, tasks[folder], args.decode_threads, worker_factory
        )
        running[job] = (gpu, folder, attempt)

    try:
        for gpu in args.gpus:
            submit(gpu)
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for job in done:
                gpu, folder, attempt = running.pop(job)
                try:
                    s = job.result()
                except Exception as exc:
                    traceback.print_exc()
                    if isinstance(exc, BrokenProcessPool):
                        pools.pop(gpu).shutdown(wait=False, cancel_futures=True)
                    if attempt < args.retries:
                        pending.append((folder, attempt + 1))
                    else:
                        failed.append(str(folder))
                else:
                    frames += s["frames"]
                    config = tasks[folder]
                    label = f"{config['dataset']}/{config['subject']}/{config['sequence']}"
                    print(
                        f"GPU {gpu} pid {s['pid']} {label} "
                        f"{s['reliable']}/{s['frames']} frames, {s['keyframes']} keys, "
                        f"{s['seconds']:.2f}s",
                        flush=True,
                    )
                submit(gpu)
    finally:
        for pool in pools.values():
            pool.shutdown(cancel_futures=True)
    seconds = perf_counter() - started
    print(
        f"Processed {frames} time points in {seconds:.2f}s, {frames / seconds:.2f} FPS. "
        f"Skipped {skipped}, failed {len(failed)}.",
        flush=True,
    )
    if failed:
        print("\n".join(failed), file=sys.stderr)
    return int(bool(failed))


def main():
    p = parser()
    args = p.parse_args()
    try:
        return schedule(jobs(args), args)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
