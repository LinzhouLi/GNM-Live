"""Copy a VFHQ snapshot via SSH and GNU tar. Re-run the same command to resume."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

# The source only needs Python 3 and tar. Return a content manifest per group
# before streaming that group so a broken connection can resume file by file.
MANIFEST = """
import hashlib, json, os, stat, sys
from pathlib import Path
group = sys.argv[1]
dirs = []
files = {}
def visit(p):
    mode = p.lstat().st_mode
    if stat.S_ISDIR(mode):
        dirs.append(str(p))
        for item in sorted(p.iterdir()):
            visit(item)
    elif stat.S_ISREG(mode):
        h = hashlib.sha256()
        with p.open("rb") as src:
            for block in iter(lambda: src.read(1048576), b""):
                h.update(block)
        files[str(p)] = [p.stat().st_size, h.hexdigest()]
    else:
        raise ValueError(str(p))
if group:
    visit(Path(group))
else:
    for p in sorted(Path(".").iterdir()):
        if not p.name.startswith("group"):
            visit(p)
print(json.dumps(dict(dirs=dirs, files=files)))
"""


def log(message):
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True) + "\n")
    tmp.replace(path)


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected[0]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected[1]


def target(root, name):
    path = root / name
    if not name or Path(name).is_absolute() or ".." in Path(name).parts or path.resolve() != path:
        raise ValueError(f"Unsafe path {name!r}")
    return path


def receive(stream, root, files, progress):
    """Publish a file only after end-to-end SHA-256 verification from disk."""
    remaining = set(files)
    with tarfile.open(fileobj=stream, mode="r|", bufsize=256 * 1024) as archive:
        for item in archive:
            name = item.name
            if name not in remaining or not item.isfile() or item.size != files[name][0]:
                raise ValueError(f"Unexpected tar member {name!r}")
            path = target(root, name)
            tmp = path.with_name("." + path.name + ".vf-part")
            if tmp.is_symlink():
                raise ValueError(f"Unexpected symlink {tmp}")
            with archive.extractfile(item) as src, tmp.open("wb") as dst:
                while block := src.read(1024 * 1024):
                    dst.write(block)
            if not matches(tmp, files[name]):
                raise ValueError(f"SHA-256 mismatch for {name}")
            os.utime(tmp, (item.mtime, item.mtime))
            tmp.replace(path)
            remaining.remove(name)
            progress(item.size)
    # GNU tar pads the final record. Drain it before checking the SSH exit code.
    while stream.read(65536):
        pass
    if remaining:
        raise ValueError(f"Truncated group, missing {len(remaining)} files")


def transfer(command, root, files, progress):
    with tempfile.TemporaryFile() as names:
        for name in files:
            names.write(os.fsencode(name) + b"\0")
        names.seek(0)
        with subprocess.Popen(command, stdin=names, stdout=subprocess.PIPE) as proc:
            try:
                receive(proc.stdout, root, files, progress)
            except BaseException:
                proc.terminate()
                raise
            if proc.wait():
                raise OSError(f"SSH tar exited with {proc.returncode}")


class Copy:
    def __init__(self, args):
        self.root = args.dest.resolve()
        self.state = args.state.resolve()
        self.ssh = [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=12",
            "-oServerAliveInterval=15",
            "-oServerAliveCountMax=4",
            "-oClearAllForwardings=yes",
            "-oForwardAgent=no",
            "-oCompression=no",
            "--",
            args.host,
        ]
        self.cd = "cd " + shlex.quote(args.source) + " && "
        self.start = self.last = time.monotonic()
        self.total = self.count = self.copied = self.done = 0
        self.group = ""

    def progress(self, size):
        self.copied += size
        if time.monotonic() - self.last >= 30:
            self.report("copying")

    def report(self, status):
        self.last = time.monotonic()
        speed = self.copied / max(0.001, self.last - self.start) / 1e6
        data = dict(
            status=status,
            group=self.group,
            groups_verified=self.done,
            units_total=len(self.groups),
            files_verified=self.count,
            bytes_verified=self.total,
            bytes_copied_this_run=self.copied,
            mb_per_second=round(speed, 2),
            updated=datetime.now().isoformat(timespec="seconds"),
        )
        save(self.state / "progress.json", data)
        log(
            f"{status} {self.group} {self.done}/{len(self.groups)} units, "
            f"{self.count} files in verified units, {self.copied / 1e9:.3f} GB copied, {speed:.2f} MB/s"
        )

    def unit(self):
        group = self.group
        manifest = self.state / (group + ".json")
        if not manifest.exists():
            cmd = shlex.join(["python3", "-B", "-c", MANIFEST, group if group != "extras" else ""])
            obj = json.loads(subprocess.check_output(self.ssh + [self.cd + cmd]))
            save(manifest, obj)
        obj = json.loads(manifest.read_text())
        for name in obj["dirs"]:
            target(self.root, name).mkdir(parents=True, exist_ok=True)
        files = obj["files"]
        stamp = self.state / (group + ".ok")
        previous = json.loads(stamp.read_text()) if stamp.exists() else {}
        pending = {}
        for name, expected in files.items():
            path = target(self.root, name)
            if name in previous and path.is_file():
                s = path.stat()
                if (
                    previous[name] == [expected[0], s.st_mtime_ns, s.st_ctime_ns]
                    and s.st_size == expected[0]
                ):
                    continue
            if not matches(path, expected):
                pending[name] = expected
        if pending:
            log(f"{group} transferring {len(pending)} of {len(files)} files")
            command = self.ssh + [
                self.cd
                + "tar --create --file=- --hard-dereference --no-recursion --null --files-from=-"
            ]
            transfer(command, self.root, pending, self.progress)
        verified = {}
        for name, (size, _) in files.items():
            s = (self.root / name).stat()
            if s.st_size != size:
                raise ValueError(f"Size mismatch {name}")
            verified[name] = [size, s.st_mtime_ns, s.st_ctime_ns]
        save(stamp, verified)
        self.count += len(files)
        self.total += sum(row[0] for row in files.values())
        self.done += 1
        self.report("verified")

    def run(self, args):
        snapshot = self.state / "snapshot.json"
        settings = dict(host=args.host, source=args.source, dest=str(self.root))
        if not snapshot.exists():
            cmd = "python3 -B -c " + shlex.quote(
                "import os,json;print(json.dumps(sorted(x for x in os.listdir('.') if x.startswith('group'))))"
            )
            groups = json.loads(subprocess.check_output(self.ssh + [self.cd + cmd]))
            if not groups or not all(re.fullmatch(r"group[0-9]+", g) for g in groups):
                raise ValueError("Unexpected source group list")
            save(snapshot, dict(settings=settings, groups=groups))
        info = json.loads(snapshot.read_text())
        if info["settings"] != settings:
            raise ValueError("State directory belongs to another copy")
        self.groups = info["groups"] + ["extras"]
        pending = self.groups.copy()
        for attempt in range(1, args.retries + 2):
            failed = []
            for group in pending:
                self.group = group
                try:
                    self.unit()
                except (
                    OSError,
                    subprocess.CalledProcessError,
                    tarfile.TarError,
                    ValueError,
                ) as exc:
                    log(f"ERROR {group} attempt {attempt}: {exc}")
                    failed.append(group)
                    time.sleep(min(60, attempt * 5))
            if not failed:
                self.report("complete")
                return
            pending = failed
        self.report("incomplete")
        raise RuntimeError(f"Retry by running again: {pending}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--retries", type=int, default=3)
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    args.state.mkdir(parents=True, exist_ok=True)
    with (args.state / "copy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.state / "pid").write_text(str(os.getpid()) + "\n")
        Copy(args).run(args)


if __name__ == "__main__":
    main()
