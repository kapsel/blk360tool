# PyInstaller spec: one-folder portable blk360tool CLI (macOS/Linux/Windows).
# Build from repo root:
#   pyinstaller --noconfirm --clean packaging/blk360tool.spec
# Optional bundled ffmpeg: set BLK360TOOL_BUNDLE_FFMPEG=/path/to/ffmpeg
import os
from PyInstaller.utils.hooks import collect_submodules

repo = os.path.abspath(os.path.join(SPECPATH, ".."))
src = os.path.join(repo, "src")
hiddenimports = collect_submodules("blk360tool") + ["numpy"]
binaries = []
ffmpeg_env = os.environ.get("BLK360TOOL_BUNDLE_FFMPEG")
if ffmpeg_env:
    if not os.path.isfile(ffmpeg_env):
        raise SystemExit(f"BLK360TOOL_BUNDLE_FFMPEG not found: {ffmpeg_env}")
    binaries.append((ffmpeg_env, "."))

a = Analysis(
    [os.path.join(SPECPATH, "entrypoint.py")],
    pathex=[src],
    binaries=binaries,
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["pytest", "build", "setuptools"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="blk360tool",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="blk360tool",
)
