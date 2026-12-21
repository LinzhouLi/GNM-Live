"""Check a built wheel against the checkout before installation or release."""

import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

SOURCE = Path(__file__).resolve().parents[1] / "src"
PATTERNS = (
    "**/*.py",
    "csrc/CMakeLists.txt",
    "csrc/*/*.cu",
    "csrc/*/*.cuh",
    "inference/profiles/*.json",
    "viewer/static/*.js",
    "viewer/static/*.css",
    "viewer/static/*.html",
)
NOTICES = {
    "LICENSE",
    "third_party/google-gnm/LICENSE",
    "third_party/FaceBoxesV2/LICENSE",
}


def check(wheel: Path) -> None:
    """Reject stale packages, incomplete source archives and stray build products."""
    expected = {
        path.relative_to(SOURCE).as_posix(): path
        for pattern in PATTERNS
        for path in (SOURCE / "gnm_live").glob(pattern)
        if path.is_file()
    }
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate paths in wheel")
        metadata = {
            PurePosixPath(name).parts[0]
            for name in names
            if name.startswith("gnm_live-") and name.endswith(".dist-info/METADATA")
        }
        if len(metadata) != 1:
            raise ValueError("Expected one GNM Live distribution")
        prefix = metadata.pop() + "/"
        required = {"METADATA", "WHEEL", "entry_points.txt", "RECORD"}
        required.update("licenses/" + name for name in NOTICES)
        wanted = set(expected) | {prefix + name for name in required}
        allowed = wanted | {prefix + "top_level.txt"}
        missing = sorted(wanted.difference(names))
        extra = sorted(set(names) - allowed)
        if missing or extra:
            raise ValueError(f"Missing {missing}, unexpected {extra}")
        for name, path in expected.items():
            if archive.read(name) != path.read_bytes():
                raise ValueError(f"Stale content in {name}")
    print(f"Verified {wheel.name} ({len(expected)} package files, {len(NOTICES)} notices)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    check(parser.parse_args().wheel)
