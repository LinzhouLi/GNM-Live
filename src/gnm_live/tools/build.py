"""Build the packaged CUDA sources outside site-packages."""

import os
import shutil
import subprocess
from pathlib import Path

from gnm_live.layout import HOME, LIB

SOURCE = Path(__file__).resolve().parents[1] / "csrc"


def build_environment() -> dict[str, str]:
    """Use a configured shell or locate the Windows C++ and Ninja tools locally."""
    env = os.environ.copy()
    if os.name != "nt" or all(shutil.which(tool) for tool in ("cl", "cmake", "ninja")):
        return env
    locator = Path(env["PROGRAMFILES(X86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not locator.is_file():
        raise RuntimeError("Install Visual Studio C++ build tools, CMake and Ninja")
    root = subprocess.check_output(
        [
            str(locator),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
            "-utf8",
        ],
        encoding="utf8",
    ).strip()
    if not root:
        raise RuntimeError("Could not find Visual Studio with C++ tooling")
    vs = Path(root)
    dev = vs / "Common7/Tools/VsDevCmd.bat"
    command = f"call {dev.name} -arch=amd64 -host_arch=amd64"
    if any((vs / "VC/Tools/MSVC").glob("14.44.*")):
        command += " -vcvars_ver=14.44"
    # Read the developer environment from a child process only.
    output = subprocess.check_output(
        ["cmd.exe", "/u", "/d", "/c", command + " >nul && set"],
        cwd=dev.parent,
        encoding="utf-16-le",
    )
    env = {
        key.upper(): value
        for row in output.splitlines()
        if "=" in row and not row.startswith("=")
        for key, value in [row.split("=", 1)]
    }
    tools = vs / "Common7/IDE/CommonExtensions/Microsoft/CMake"
    env["PATH"] = os.pathsep.join([str(tools / "CMake/bin"), str(tools / "Ninja"), env["PATH"]])
    return env


def build(arch: str | None, jobs: int) -> None:
    """Generate a per-compute-capability build and install the shared libraries."""
    if arch is None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Specify --arch when building without an active CUDA device")
        arch = "%d%d" % torch.cuda.get_device_capability()
    if not arch.isdecimal() or not 2 <= len(arch) <= 3 or jobs < 1:
        raise ValueError("Expected a numeric SM architecture and a positive job count")
    env = build_environment()
    for tool in ("cmake", "ninja", "nvcc"):
        if not shutil.which(tool, path=env["PATH"]):
            raise RuntimeError(f"Missing {tool}. Check the CUDA and CMake toolchain")
    output = HOME / "build" / f"sm{arch}"
    output.mkdir(parents=True, exist_ok=True)
    steps = [
        [
            "-S",
            str(SOURCE),
            "-B",
            str(output),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            f"-DCMAKE_INSTALL_PREFIX={LIB.as_posix()}",
        ],
        ["--build", str(output), "--parallel", str(jobs)],
        ["--install", str(output)],
    ]
    for args in steps:
        subprocess.run([shutil.which("cmake", path=env["PATH"]), *args], env=env, check=True)
