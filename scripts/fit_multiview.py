"""Schedule calibrated sequences on one persistent process per GPU."""

import argparse
import csv
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.offline.schedule import add_batch_options, schedule, validate_batch_options

DEFAULT_STRIDES = {"nersemble": 5, "ava256": 1}
DATASETS = tuple(DEFAULT_STRIDES)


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
    add_batch_options(p, default_gpus=[0, 1, 2, 3])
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
    validate_batch_options(args)
    if (
        args.start < 0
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


def main():
    p = parser()
    args = p.parse_args()
    try:
        return schedule(jobs(args), args)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
