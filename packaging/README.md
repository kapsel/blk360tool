# Portable binary builds

Build a self-contained `blk360tool` CLI for macOS, Linux or Windows with
PyInstaller (one-folder mode).  The bundle embeds Python, NumPy and all
`blk360tool` modules.  If `--ffmpeg` (or `BLK360TOOL_BUNDLE_FFMPEG`) is given,
that `ffmpeg` executable is copied next to the binary and discovered at
runtime by `blk360tool.tools.find_ffmpeg()` (env override
`BLK360TOOL_FFMPEG` still wins, then system `PATH`).

```sh
python -m pip install -e ".[dev]" pyinstaller
python packaging/build.py --ffmpeg /path/to/ffmpeg
# -> dist/blk360tool/blk360tool[.exe] + dist/blk360tool.tar.gz / .zip
```

Build separately on each target OS/architecture (PyInstaller cannot
cross-compile).  `.github/workflows/portable.yml` runs the matrix:
macOS Intel (`macos-13`), macOS arm64 (`macos-14`), Linux x86_64 and
Windows x86_64, uploads archives, and smoke-tests each built executable.
Unsigned macOS/Windows builds may require Gatekeeper/SmartScreen approval;
code-signing certificates can be passed to the build later without changing
the packaging layout.
