"""Locate external helper executables (portable-bundle aware)."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager


def find_ffmpeg(required=True):
    """Return the ffmpeg executable path.

    Resolution order:
    1. ``BLK360TOOL_FFMPEG`` environment override.
    2. A bundled ``ffmpeg``/``ffmpeg.exe`` next to the frozen executable or
       inside PyInstaller's extraction directory (``sys._MEIPASS``).
    3. ``ffmpeg`` on ``PATH``.

    Raises ``FileNotFoundError`` with an actionable message when missing and
    ``required`` is true; otherwise returns ``None``.
    """
    env = os.environ.get("BLK360TOOL_FFMPEG")
    if env:
        if os.path.exists(env):
            return env
        found = shutil.which(env)
        if found:
            return found
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates = []
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        candidates += [os.path.join(bundle_root, exe_name),
                       os.path.join(bundle_root, "bin", exe_name)]
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        candidates += [os.path.join(exe_dir, exe_name),
                       os.path.join(exe_dir, "bin", exe_name),
                       os.path.join(exe_dir, "_internal", exe_name),
                       os.path.join(exe_dir, "_internal", "bin", exe_name)]
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("ffmpeg")
    if found:
        return found
    if required:
        raise FileNotFoundError(
            "ffmpeg not found. Install ffmpeg, set BLK360TOOL_FFMPEG, or use "
            "a portable build that bundles ffmpeg."
        )
    return None


@contextmanager
def atomic_output(path):
    """Yield a temporary path next to ``path``; atomically replace on success.

    Ensures interrupted/failed writes never leave a truncated final file.
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix="." + os.path.basename(path) + ".", suffix=".part",
        dir=directory)
    os.close(fd)
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
