"""GNM Live entry points. Only import the dependencies of the selected command."""

import argparse
import subprocess
import sys
from pathlib import Path

from .layout import MODEL


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="gnm-live", description="Real-time 3D head tracking")
    commands = root.add_subparsers(dest="command")
    viewer = commands.add_parser("viewer", help="Run the local browser workbench")
    viewer.add_argument("--video", type=Path, help="Offer this local video as a live input")
    viewer.add_argument("--port", type=int, default=18995)
    viewer.add_argument("--open", action="store_true", help="Open the default web browser")
    doctor = commands.add_parser("doctor", help="Check CUDA, native libraries and assets")
    doctor.add_argument("--smoke", action="store_true", help="Also load models and warm up the GPU")
    build = commands.add_parser("build", help="Build and install the native CUDA modules")
    build.add_argument("--arch", help="Compute capability such as 89. Auto-detected by default")
    build.add_argument("--jobs", type=int, default=3)
    prepare = commands.add_parser(
        "prepare-models", help="Convert the official GNM v4.0 checkpoints"
    )
    prepare.add_argument("--checkpoints", type=Path, required=True)
    commands.add_parser("tune", help="Tune cuBLASLt on synthetic inputs")
    for command, help_text in (
        ("track", "Export a video as a sequence of fits"),
        ("benchmark", "Measure synchronized per-frame tracking latency"),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--gmr", choices=("every", "first"), default="every")
        sub.add_argument("--frames", type=int, help="Limit the number of input frames")
        if command == "track":
            sub.add_argument("--output", type=Path, required=True, help="New output directory")
    return root


def serve(args) -> None:
    from .viewer.engine import Engine
    from .viewer.server import Server

    if args.video is not None and not args.video.is_file():
        raise ValueError("Expected a readable local video file")
    if not 0 <= args.port <= 65535:
        raise ValueError("Invalid port")
    engine = Engine(args.video.resolve() if args.video else None)
    with Server(args.port, engine) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("GNM Live", url, flush=True)
        engine.thread.start()
        try:
            if args.open:
                import webbrowser

                webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            engine.close()


def main(argv=None) -> int:
    """Launch the viewer by default. Start expensive GPU work only on demand."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["viewer", *argv]
    args = parser().parse_args(argv)
    try:
        match args.command:
            case "viewer":
                serve(args)
            case "doctor":
                from .tools.doctor import check_runtime

                return check_runtime(args.smoke)
            case "build":
                from .tools.build import build

                build(args.arch, args.jobs)
            case "prepare-models":
                from .tools.prepare import prepare_models

                sys.dont_write_bytecode = True
                prepare_models(args.checkpoints.resolve(), MODEL)
            case "tune":
                from .tools.tune import tune_all

                tune_all()
            case "track" | "benchmark":
                from .io.video import process_video

                process_video(args.input, args.gmr, args.frames, getattr(args, "output", None))
    except (ValueError, OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"gnm-live: {exc}", file=sys.stderr)
        return 1
    return 0
