#!/usr/bin/env python3
"""Build a portable one-folder blk360tool bundle with PyInstaller.

Usage:
  python packaging/build.py [--ffmpeg /path/to/ffmpeg] [--out-dir dist]

Creates dist/blk360tool/<blk360tool executable> plus a .zip/.tar.gz archive
next to it.  Run on each target OS/architecture (PyInstaller does not
cross-compile).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def make_archive(bundle_dir, out_dir):
    base = os.path.join(out_dir, "blk360tool")
    if sys.platform == "win32":
        path = base + ".zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _dirs, files in os.walk(bundle_dir):
                for fn in files:
                    full = os.path.join(root, fn)
                    zf.write(full, os.path.relpath(full, os.path.dirname(bundle_dir)))
    else:
        path = base + ".tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            tf.add(bundle_dir, arcname="blk360tool")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ffmpeg", default=os.environ.get("BLK360TOOL_BUNDLE_FFMPEG"),
                    help="optional ffmpeg executable to bundle")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "dist"))
    ap.add_argument("--no-archive", action="store_true")
    args = ap.parse_args(argv)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(REPO, "src") + os.pathsep + env.get("PYTHONPATH", "")
    if args.ffmpeg:
        if not os.path.isfile(args.ffmpeg):
            raise SystemExit(f"--ffmpeg not found: {args.ffmpeg}")
        env["BLK360TOOL_BUNDLE_FFMPEG"] = os.path.abspath(args.ffmpeg)
    cmd = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
        "--distpath", os.path.abspath(args.out_dir),
        "--workpath", os.path.join(REPO, "build", "pyinstaller"),
        os.path.join(HERE, "blk360tool.spec"),
    ]
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    bundle_dir = os.path.join(os.path.abspath(args.out_dir), "blk360tool")
    exe = os.path.join(bundle_dir, "blk360tool.exe" if os.name == "nt"
                       else "blk360tool")
    if not os.path.exists(exe):
        raise SystemExit(f"built executable missing: {exe}")
    print(f"built: {exe}")
    if not args.no_archive:
        print(f"archive: {make_archive(bundle_dir, os.path.abspath(args.out_dir))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
