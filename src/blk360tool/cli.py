#!/usr/bin/env python3
"""Command-line interface for blk360tool.

Commands:
    discover     map target E57s to raw dataentry bins
    inspect      verify one E57 (header/XML/blocks/points/payload/checksums)
    verify-all   verify all target E57s, optionally payload/full roundtrip
    stats        point-cloud range/intensity/duplicate/grid statistics
    filter       apply configurable filters and optionally write a new E57
    export       decode source (oracle/target/raw/synthetic) -> E57
    e2e          export + compare against target
    compare      compare produced E57 vs target E57
    roundtrip    read -> write_e57 -> read-back roundtrip test
    batch        batch runner (verify/discover/stats/filter/e2e)
    colour       project RGB photos and blend seam-free colour onto an E57
    convert      one-command raw capture -> filtered/coloured/metadata E57
    calibrate    fit per-scan range/elevation calibration against a target E57
    panorama     stitch all raw RGB photos into a seamless equirectangular panorama
    thermal      project Lepton thermal frames and colour an E57
    align        measure photo<->scan alignment correlation against a reference
    merge        merge multiple E57s, optionally ICP-registering them
    ply          export an E57 point cloud to PLY
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

from . import pipeline as PL
from ._version import __version__
from .commands import (
    _print_json,
    _emit,
    _human_summary,
    add_filter_args,
    filter_config_from_args,
    _explicit_filter_overrides,
    _filter_is_active,
    cmd_discover,
    cmd_inspect,
    _select_roundtrip_files,
    verify_all_impl,
    cmd_verify_all,
    cmd_stats,
    cmd_filter,
    _resolve_pair_and_targets,
    export_impl,
    cmd_export,
    cmd_compare,
    cmd_roundtrip,
    _select_pairs,
    cmd_batch,
    _emit_report,
    _parse_seq_scan,
    _target_for,
    _seq_proto,
    cmd_colour,
    cmd_convert,
    _find_scan_bin,
    cmd_calibrate,
    _write_panorama_file,
    _panorama_one,
    cmd_panorama,
    cmd_thermal,
    cmd_undistort,
    cmd_cache,
    cmd_html3d,
    cmd_align,
    cmd_merge,
    cmd_ply,
)

# ---------------------------------------------------------------------------
# Configuration / environment defaults
# ---------------------------------------------------------------------------


def _load_config():
    paths = []
    env_cfg = os.environ.get("BLK360TOOL_CONFIG")
    if env_cfg:
        paths.append(env_cfg)
    paths += [
        os.path.expanduser("~/.config/blk360tool/config.json"),
        os.path.expanduser("~/.blk360tool.json"),
    ]
    for path in paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser():
    cfg = _load_config()
    raw_default = os.environ.get(
        "BLK360TOOL_RAW_DIR", cfg.get("raw_dir", "raw"))
    target_default = os.environ.get(
        "BLK360TOOL_TARGET_DIR", cfg.get("target_dir", "target"))
    cache_default = os.environ.get(
        "BLK360TOOL_CACHE_DIR", cfg.get("cache_dir"))
    if cache_default and not os.environ.get("BLK360TOOL_CACHE_DIR"):
        os.environ["BLK360TOOL_CACHE_DIR"] = str(cache_default)
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--quiet", action="store_true",
                   help="suppress stdout output")
    p.add_argument("--log-file", default=None,
                   help="write stdout/JSON output to this log file")
    p.add_argument("--no-jpeg-cache", action="store_true",
                   help="disable decoded-JPEG disk cache for this run")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("discover", help="map target E57s to raw dataentry bins")
    sp.add_argument("--target-dir", default=target_default)
    sp.add_argument("--raw-dir", default=raw_default)
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_discover)

    sp = sub.add_parser("inspect", help="verify one E57 file")
    sp.add_argument("path")
    sp.add_argument("--no-decode", action="store_true")
    sp.add_argument("--roundtrip", action="store_true",
                    help="payload byte-identical roundtrip in memory")
    sp.add_argument("--full-roundtrip", action="store_true",
                    help="read -> write_e57 -> read-back to temp file")
    sp.add_argument("--checksums", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="verify per-page CRC-32C checksums (default: on)")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("verify-all", help="verify all target E57 files")
    sp.add_argument("--target-dir", default=target_default)
    sp.add_argument("--raw-dir", default=raw_default)
    sp.add_argument("--no-decode", action="store_true")
    sp.add_argument("--roundtrip", type=int, default=0,
                    help="number of evenly spaced files to payload-roundtrip")
    sp.add_argument("--roundtrip-files", nargs="*", default=None)
    sp.add_argument("--full-roundtrip", type=int, default=0,
                    help="number of evenly spaced files for full write roundtrip")
    sp.add_argument("--variant", choices=["normal", "thermal", "both"], default="both")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_verify_all)

    sp = sub.add_parser("stats", help="point-cloud statistics")
    sp.add_argument("path", nargs="?", default=None)
    sp.add_argument("--decode-source", default=None,
                    help="oracle[:path] | npz:path | target[:path] | synthetic:...")
    sp.add_argument("--no-clusters", action="store_true")
    sp.add_argument("--cluster-gap", type=float, default=0.5)
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_stats)

    sp = sub.add_parser("filter", help="apply configurable point-cloud filters")
    sp.add_argument("path", nargs="?", default=None)
    sp.add_argument("--decode-source", default=None)
    sp.add_argument("--out", default=None)
    sp.add_argument("--xml-template", default=None)
    sp.add_argument("--name", default=None, help="E57 scan name")
    sp.add_argument("--compare-target", default=None)
    sp.add_argument("--with-stats", action="store_true")
    sp.add_argument("--report", default=None)
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--preset", choices=sorted(PL.FILTER_PRESETS),
                    default="clean",
                    help="filter preset (default: clean; use none for no preset)")
    sp.add_argument("--target-threshold", type=float, default=None,
                    help="override MLP target-like threshold")
    sp.add_argument("--target-score-out", default=None,
                    help="write per-cell target-like scores to .npz")
    add_filter_args(sp)
    sp.set_defaults(func=cmd_filter)

    def add_export_common(sp):
        sp.add_argument("--seq", type=int, default=None)
        sp.add_argument("--scan", type=int, default=None)
        sp.add_argument("--target", default=None,
                        help="explicit target E57 (also XML template by default)")
        sp.add_argument("--bin", default=None, help="explicit raw dataentry .bin")
        sp.add_argument("--target-dir", default=target_default)
        sp.add_argument("--raw-dir", default=raw_default)
        sp.add_argument("--variant", choices=["normal", "thermal"], default="normal")
        sp.add_argument("--name", default=None, help="E57 scan name")
        sp.add_argument("--decode-source", default=None,
                        help="oracle[:path] | npz:path | target[:path] | raw[:path] | synthetic:...")
        sp.add_argument("--allow-fallback", action="store_true",
                        help="if raw decoder not ready, fall back to synthetic points")
        sp.add_argument("--xml-template", default=None)
        sp.add_argument("--out", required=True)
        sp.add_argument("--out-report", default=None)
        sp.add_argument("--verify", action="store_true")
        sp.add_argument("--tol-xyz", type=float, default=1e-4)
        sp.add_argument("--tol-intensity", type=float, default=1e-5)
        sp.add_argument("--json", action="store_true")
        add_filter_args(sp)

    sp = sub.add_parser("export", help="decode source -> E57 (optionally verify)")
    add_export_common(sp)
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("e2e", help="export + compare against target")
    add_export_common(sp)
    sp.set_defaults(func=lambda a: cmd_export(_ForceVerify(a)))

    sp = sub.add_parser("compare", help="compare produced E57 vs target E57")
    sp.add_argument("produced")
    sp.add_argument("target")
    sp.add_argument("--tol-xyz", type=float, default=1e-4)
    sp.add_argument("--tol-intensity", type=float, default=1e-5)
    sp.add_argument("--reuse-target", action="store_true",
                    help="read target points once (saves one read)")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("roundtrip", help="read -> write_e57 -> read-back roundtrip")
    sp.add_argument("path")
    sp.add_argument("--out", default=None)
    sp.add_argument("--report", default=None)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_roundtrip)

    sp = sub.add_parser("batch", help="batch runner over scans")
    sp.add_argument("--mode", required=True,
                    choices=["verify", "discover", "stats", "filter", "e2e",
                             "convert", "panorama", "undistort"])
    sp.add_argument("--target-dir", default=target_default)
    sp.add_argument("--raw-dir", default=raw_default)
    sp.add_argument("--seq", type=int, default=None)
    sp.add_argument("--scan", type=int, default=None)
    sp.add_argument("--scans", default=None, help="comma list seq/scan, e.g. 1/96,24/1771")
    sp.add_argument("--limit", type=int, default=None)
    sp.add_argument("--variant", choices=["normal", "thermal"], default="normal")
    sp.add_argument("--both-variants", action="store_true")
    sp.add_argument("--decode-source", default=target_default)
    sp.add_argument("--allow-fallback", action="store_true")
    sp.add_argument("--xml-template", default=None)
    sp.add_argument("--out-dir", default=None)
    sp.add_argument("--tol-xyz", type=float, default=1e-4)
    sp.add_argument("--tol-intensity", type=float, default=1e-5)
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--out", default=None)
    # verify mode options
    sp.add_argument("--no-decode", action="store_true")
    sp.add_argument("--roundtrip", type=int, default=0)
    sp.add_argument("--roundtrip-files", nargs="*", default=None)
    sp.add_argument("--full-roundtrip", type=int, default=0)
    sp.add_argument("--preset", choices=sorted(PL.FILTER_PRESETS),
                    default="clean")
    sp.add_argument("--colour", action=argparse.BooleanOptionalAction,
                    default=None)
    sp.add_argument("--resume", action=argparse.BooleanOptionalAction,
                    default=True, help="skip existing outputs (default: on)")
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    add_filter_args(sp)
    sp.set_defaults(func=cmd_batch)

    c = sub.add_parser("colour", help="project RGB photos and blend colours onto an E57")
    c.add_argument("file", help="input E57 (e.g. target/blk360_seq024_scan1771.e57)")
    c.add_argument("--out", help="output coloured E57")
    c.add_argument("--raw-dir", default=raw_default)
    c.add_argument("--target-dir", default=target_default)
    c.add_argument("--seq", type=int, default=None)
    c.add_argument("--limit", type=int, default=None, help="process only first N points")
    c.add_argument("--hdr", action="store_true", help="merge 1:4:16 exposure brackets")
    c.add_argument("--feather", type=float, default=0.10)
    c.add_argument("--scale", type=float, default=0.16)
    c.add_argument("--angle-power", type=float, default=1.0)
    c.add_argument("--no-mirror", action="store_true",
                   help="project into the photos as stored instead of a mirrored "
                        "copy (same colours)")
    c.add_argument("--no-lens-distortion", action="store_true",
                   help="use legacy pinhole projection without lens distortion")
    c.add_argument("--calibration", default=None,
                   help="JSON calibration file (recorded in report)")
    c.add_argument("--occlusion", action="store_true",
                   help="apply per-photo z-buffer occlusion test")
    c.add_argument("--occlusion-tol", type=float, default=0.08)
    c.add_argument("--solve-gains", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="solve per-photo gains from overlaps (default: on)")
    c.add_argument("--auto-neutral", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="estimate scene neutral gains automatically (default: on)")
    c.add_argument("--q-fit", action="store_true", help="use the old fitted head-to-scan rotation (photos "
                        "about 4 degrees off; for comparison only)")
    c.add_argument("--xml-template", default=None)
    c.add_argument("--compare-target", default=None)
    c.add_argument("--align-points", type=int, default=120000)
    c.add_argument("--photometric-profile", default=None,
                   help="JSON photometric profile to apply")
    c.add_argument("--tune-photometric", action="store_true",
                   help="fit photometric profile against target E57")
    c.add_argument("--photometric-out", default=None,
                   help="write fitted/applied photometric profile JSON")
    c.add_argument("--gamma", type=float, default=1.0)
    c.add_argument("--contrast", type=float, default=1.0)
    c.add_argument("--saturation", type=float, default=1.0)
    c.add_argument("--brightness", type=float, default=0.0)
    c.add_argument("--tone-map", choices=["none", "reinhard", "filmic"],
                   default="none")
    c.add_argument("--tone-exposure", type=float, default=1.0)
    c.add_argument("--report", default=None)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_colour)

    th = sub.add_parser("thermal", help="project thermal frames and colour an E57")
    th.add_argument("file")
    th.add_argument("--out")
    th.add_argument("--raw-dir", default=raw_default)
    th.add_argument("--target-dir", default=target_default)
    th.add_argument("--seq", type=int, default=None)
    th.add_argument("--limit", type=int, default=None)
    th.add_argument("--rule", choices=("minr2", "first"), default="minr2")
    th.add_argument("--mirror-u", action="store_true")
    th.add_argument("--xml-template", default=None)
    th.add_argument("--compare-target", default=None)
    th.add_argument("--report", default=None)
    th.add_argument("--json", action="store_true")
    th.set_defaults(func=cmd_thermal)

    al = sub.add_parser("align", help="measure photo<->scan alignment correlation")
    al.add_argument("file")
    al.add_argument("--raw-dir", default=raw_default)
    al.add_argument("--seq", type=int, default=None)
    al.add_argument("--align-points", type=int, default=120000)
    al.add_argument("--no-mirror", action="store_true")
    al.add_argument("--q-fit", action="store_true")
    al.add_argument("--no-lens-distortion", action="store_true",
                    help="use legacy pinhole projection without lens distortion")
    al.add_argument("--json", action="store_true")
    al.set_defaults(func=cmd_align)

    sp = sub.add_parser("convert", help="one-command raw capture -> finished E57")
    sp.add_argument("bin", nargs="?", default=None)
    sp.add_argument("--seq", type=int, default=None)
    sp.add_argument("--scan", type=int, default=None)
    sp.add_argument("--raw-dir", default=raw_default)
    sp.add_argument("--out", default=None,
                    help="output E57 (default: blk360_seqNNN_scanMMMM.e57)")
    sp.add_argument("--colour", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="colour from RGB photos (default: auto when ffmpeg "
                         "and photos are available)")
    sp.add_argument("--thermal", action="store_true")
    sp.add_argument("--hdr", action="store_true")
    sp.add_argument("--solve-gains", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="solve per-photo gains from overlaps (default: on)")
    sp.add_argument("--preset", choices=sorted(PL.FILTER_PRESETS),
                    default="clean",
                    help="filter preset (default: clean; use none to skip)")
    sp.add_argument("--fit-to", default=None)
    sp.add_argument("--auto-calibrate", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="auto fit/estimate calibration (default: on)")
    sp.add_argument("--calibration", default=None,
                    help="JSON calibration file to use instead of auto fit")
    sp.add_argument("--geometry", default=None,
                    choices=("mirror_model", "single_offset"),
                    help="mirror_model: follow the mirror through the scan "
                         "(default without a target or calibration file); "
                         "single_offset: one mirror offset per scan, as in "
                         "the older reference exports")
    sp.add_argument("--check-alignment", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="warn when the two halves of the scan do not match "
                         "where they overlap (default: on)")
    sp.add_argument("--correct-alignment", action="store_true",
                    help="estimate the mirror tilt behind such a mismatch from "
                         "the scan and remove it from the points; refused when "
                         "it is poorly determined or the photos contradict it")
    sp.add_argument("--range-smoothing", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="average each range with similar neighbours "
                         "(default: off)")
    sp.add_argument("--signal-ranges", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="let the range offset follow the signal strength "
                         "(default: only with --range-smoothing)")
    sp.add_argument("--occlusion", action="store_true",
                    help="apply per-photo z-buffer occlusion test")
    sp.add_argument("--occlusion-tol", type=float, default=0.08)
    sp.add_argument("--target-dir", default=target_default)
    sp.add_argument("--no-metadata", action="store_true")
    sp.add_argument("--progress", action="store_true")
    sp.add_argument("--auto-neutral", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="estimate scene neutral gains automatically (default: on)")
    sp.add_argument("--no-lens-distortion", action="store_true",
                    help="use legacy pinhole projection without lens distortion")
    sp.add_argument("--name", default=None, help="E57 scan name")
    sp.add_argument("--xml-template", default=None)
    sp.add_argument("--photometric-profile", default=None,
                    help="JSON photometric profile to apply")
    sp.add_argument("--tune-photometric", action="store_true",
                    help="fit photometric profile against target E57")
    sp.add_argument("--photometric-out", default=None,
                    help="write fitted/applied photometric profile JSON")
    sp.add_argument("--gamma", type=float, default=1.0)
    sp.add_argument("--contrast", type=float, default=1.0)
    sp.add_argument("--saturation", type=float, default=1.0)
    sp.add_argument("--brightness", type=float, default=0.0)
    sp.add_argument("--tone-map", choices=["none", "reinhard", "filmic"],
                    default="none")
    sp.add_argument("--tone-exposure", type=float, default=1.0)
    sp.add_argument("--report", default=None)
    sp.add_argument("--json", action="store_true")
    add_filter_args(sp)
    sp.set_defaults(func=cmd_convert)

    sp = sub.add_parser("calibrate", help="fit per-scan range/elevation calibration")
    sp.add_argument("bin", nargs="?", default=None)
    sp.add_argument("--seq", type=int, default=None)
    sp.add_argument("--scan", type=int, default=None)
    sp.add_argument("--raw-dir", default=raw_default)
    sp.add_argument("--target-dir", default=target_default)
    sp.add_argument("--target", default=None)
    sp.add_argument("--metadata-only", action="store_true",
                    help="compute it from the capture even if a target exists")
    sp.add_argument("--scan-index", type=int, default=None,
                    help="data3D scan index in a multi-scan target E57")
    sp.add_argument("--refine", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="iteratively refine target fit (default: on)")
    sp.add_argument("--multi", action="store_true",
                    help="fit/refine all raw/target scan pairs into a bundle")
    sp.add_argument("--out", default=None)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_calibrate)

    sp = sub.add_parser("panorama", help="stitch raw RGB photos into an equirectangular panorama")
    sp.add_argument("--seq", type=int, default=None)
    sp.add_argument("--scan", type=int, default=None)
    sp.add_argument("--seqs", default=None, help="comma-separated sequence numbers for batch")
    sp.add_argument("--all", action="store_true", help="batch all sequences with scans")
    sp.add_argument("--raw-dir", default=raw_default)
    sp.add_argument("--out", default=None)
    sp.add_argument("--out-dir", default=None)
    sp.add_argument("--width", type=int, default=4096)
    sp.add_argument("--height", type=int, default=2048)
    sp.add_argument("--hdr", action=argparse.BooleanOptionalAction, default=True,
                    help="merge the exposures of a bracketed scan (default: on)")
    sp.add_argument("--level", action=argparse.BooleanOptionalAction, default=True,
                    help="level the picture with the scanner's tilt sensor "
                         "(default: on)")
    sp.add_argument("--no-mirror", action="store_true")
    sp.add_argument("--mirror-u", action="store_true",
                    help="mirror thermal/panorama U axis")
    sp.add_argument("--thermal", action="store_true")
    sp.add_argument("--feather", type=float, default=0.15)
    sp.add_argument("--angle-power", type=float, default=1.0)
    sp.add_argument("--solve-gains", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="match the photos to each other by gains solved from "
                         "their overlaps; can shift colours (default: off)")
    sp.add_argument("--auto-neutral", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="estimate scene neutral gains automatically (default: on)")
    sp.add_argument("--blend-mode",
                    choices=["feather", "top2", "dominant", "multiband"],
                    default="feather")
    sp.add_argument("--tone-map", choices=["none", "reinhard", "filmic"],
                    default="none")
    sp.add_argument("--tone-exposure", type=float, default=1.0)
    sp.add_argument("--denoise", type=float, default=0.0)
    sp.add_argument("--denoise-passes", type=int, default=1)
    sp.add_argument("--tile-rows", type=int, default=None,
                    help="render in horizontal bands of this height")
    sp.add_argument("--scale", type=float, default=0.16,
                    help="fixed scale of linear output; not used with the "
                         "default sRGB output")
    sp.add_argument("--max-photos", type=int, default=None)
    sp.add_argument("--depth-width", type=int, default=2048)
    sp.add_argument("--depth-cache-dir", default=cache_default,
                    help="cache dir for decoded scan depth grids")
    sp.add_argument("--no-depth", action="store_true",
                    help="disable scan-depth parallax correction")
    sp.add_argument("--no-lens-distortion", action="store_true",
                    help="use legacy pinhole projection without lens distortion")
    sp.add_argument("--calibration", default=None,
                    help="JSON calibration file for depth-grid decoding")
    sp.add_argument("--no-thermal-radiometric", action="store_true",
                    help="disable thermal frame-to-frame gain/offset matching")
    sp.add_argument("--sharpen", type=float, default=0.0,
                    help="unsharp-mask strength (e.g. 0.25-0.5)")
    sp.add_argument("--gamma", type=float, default=1.0)
    sp.add_argument("--contrast", type=float, default=1.0)
    sp.add_argument("--saturation", type=float, default=1.0)
    sp.add_argument("--brightness", type=float, default=0.0)
    sp.add_argument("--lat-min", type=float, default=-90.0)
    sp.add_argument("--lat-max", type=float, default=90.0)
    sp.add_argument("--bit-depth", type=int, choices=[8, 16], default=8)
    sp.add_argument("--html-out", default=None)
    sp.add_argument("--cubemap-dir", default=None)
    sp.add_argument("--face-size", type=int, default=1024)
    sp.add_argument("--stereo-out", default=None)
    sp.add_argument("--stereo-size", type=int, default=1024)
    sp.add_argument("--stereo-width", type=int, default=None)
    sp.add_argument("--stereo-height", type=int, default=None)
    sp.add_argument("--stereo-fov", type=float, default=180.0)
    sp.add_argument("--stereo-lon", type=float, default=0.0,
                    help="stereographic centre longitude in degrees")
    sp.add_argument("--stereo-lat", type=float, default=0.0,
                    help="stereographic centre latitude in degrees")
    sp.add_argument("--contact-sheet", default=None)
    sp.add_argument("--report", default=None)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_panorama)

    sp = sub.add_parser("merge", help="merge multiple E57 scans (optional ICP registration)")
    sp.add_argument("inputs", nargs="+")
    sp.add_argument("--out", default=None)
    sp.add_argument("--icp", action="store_true")
    sp.add_argument("--global", dest="global_register", action="store_true",
                    help="global overlap graph + pose graph + loop closure")
    sp.add_argument("--min-overlap", type=float, default=0.15)
    sp.add_argument("--no-loop-closure", action="store_true")
    sp.add_argument("--max-points", type=int, default=20000)
    sp.add_argument("--xml-template", default=None)
    sp.add_argument("--no-row-offset", action="store_true")
    sp.add_argument("--transforms", nargs="*", default=None,
                    help="optional .npy 4x4 transforms (non-ICP mode)")
    sp.add_argument("--no-stream", action="store_true",
                    help="disable streaming merge (load full clouds)")
    sp.add_argument("--report", default=None)
    sp.set_defaults(func=cmd_merge)

    sp = sub.add_parser("undistort", help="undistort raw sequence RGB JPEG photos")
    sp.add_argument("--seq", type=int, default=None)
    sp.add_argument("--raw-dir", default=raw_default)
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--camera", default=None,
                    help="comma-separated camera ids (default 1,2,3)")
    sp.add_argument("--max-photos", type=int, default=None)
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--format", choices=["jpg", "png"], default="jpg")
    sp.add_argument("--develop", action="store_true",
                    help="apply white balance/colour matrix to developed output")
    sp.add_argument("--auto-scale", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="auto-scale rectified focal length to retain FOV (default: on)")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--report", default=None)
    sp.set_defaults(func=cmd_undistort)

    sp = sub.add_parser("html3d", help="export an E57 to a self-contained 3D HTML viewer")
    sp.add_argument("file")
    sp.add_argument("--out", default=None)
    sp.add_argument("--max-points", type=int, default=50000)
    sp.add_argument("--title", default=None)
    sp.add_argument("--scan-index", type=int, default=0)
    sp.add_argument("--report", default=None)
    sp.set_defaults(func=cmd_html3d)

    sp = sub.add_parser("cache", help="inspect or clean cached artifacts")
    sp.add_argument("--dir", default=None)
    sp.add_argument("--clean", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--report", default=None)
    sp.set_defaults(func=cmd_cache)

    pl = sub.add_parser("ply", help="export an E57 to PLY")
    pl.add_argument("file")
    pl.add_argument("--out", default=None,
                    help="output PLY (default: input stem + .ply)")
    pl.add_argument("--limit", type=int, default=None)
    pl.add_argument("--scan-index", type=int, default=0,
                    help="data3D scan index for multi-scan E57 files")
    pl.add_argument("--ascii", action="store_true")
    pl.set_defaults(func=cmd_ply)
    return p


class _ForceVerify:
    """Wrapper that sets verify=True for the e2e alias."""
    def __init__(self, args):
        self.__dict__.update(vars(args))
        self.verify = True

    def __getattr__(self, name):
        return getattr(self, "_args", None) and getattr(self._args, name)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "no_jpeg_cache", False):
        os.environ["BLK360TOOL_DISABLE_JPEG_CACHE"] = "1"
    if args.command == "e2e":
        # _ForceVerify only has __dict__; make attribute access work directly
        if not hasattr(args, "verify") or not args.verify:
            args.verify = True
    sink = None
    try:
        log_file = getattr(args, "log_file", None)
        quiet = getattr(args, "quiet", False)
        if log_file:
            parent = os.path.dirname(os.path.abspath(log_file))
            if parent:
                os.makedirs(parent, exist_ok=True)
            sink = open(log_file, "w")
        elif quiet:
            sink = open(os.devnull, "w")
        ctx = contextlib.redirect_stdout(sink) if sink is not None else contextlib.nullcontext()
        with ctx:
            return args.func(args)
    except NotImplementedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        if sink is not None:
            sink.close()


if __name__ == "__main__":
    sys.exit(main())
