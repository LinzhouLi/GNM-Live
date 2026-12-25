"""Resume, retry and publish independent sequences with a persistent process per GPU."""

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

_worker = None


def add_batch_options(parser, *, default_gpus=None):
    parser.add_argument(
        "--gpus", type=int, nargs="+", default=default_gpus, required=default_gpus is None
    )
    parser.add_argument("--keyframes", type=int, default=32, choices=(32, 64))
    parser.add_argument("--decode-threads", type=int, default=3)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--previews", type=int, default=3, help="Sampled JPEG sheets per sequence")


def validate_batch_options(args):
    if min(args.gpus) < 0 or len(args.gpus) != len(set(args.gpus)):
        raise ValueError("Specify each GPU once with a nonnegative ID")
    if args.retries < 0 or not 1 <= args.decode_threads <= 16 or not 1 <= args.previews <= 16:
        raise ValueError("Invalid retries, threads or previews")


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


def process(gpu, folder, config, threads):
    global _worker
    if _worker is None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Import the GPU stack only after pinning this process to its device.
        from .worker import Worker

        _worker = Worker()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".working-") as work:
        tmp = Path(work)
        summary = _worker.run(config, tmp, threads)
        for name in summary["files"]:
            (tmp / name).replace(folder / name)
        (tmp / "summary.json").replace(folder / "summary.json")
        return summary


def schedule(tasks, args):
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
        job = pools[gpu].submit(process, gpu, folder, tasks[folder], args.decode_threads)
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
