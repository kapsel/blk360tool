"""Sequence-level API: everything recorded by one press of the button.

A capture folder holds ``dataentry_<n>.proto/.bin`` pairs (scan, photos,
thermal frames, IMU) and one ``datasequence_<s>.proto`` per sequence.  This
module works in terms of a sequence number, for applications that list,
preview and export whole sequences:

- :func:`scan_entry` finds the sequence's scan capture.
- :func:`convert_sequence` decodes and filters the scan once and colours it
  from the photos and/or the thermal frames.
- :func:`write_e57` writes a :class:`Capture` with full metadata.
- :func:`panorama` joins the photos into one picture, with or without the scan
  data.
- :func:`paint_points` colours arbitrary scanner-frame points from the photos.
- :func:`level_rotation` is the rotation that levels the scanner frame using
  the IMU tilt.

Data problems (missing scan entry, no photos, ...) raise
:class:`SequenceError`.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import colour as acl
from . import core
from . import pipeline as PL

DEFAULT_PRESET = "clean"


class SequenceError(ValueError):
    """The capture folder does not hold what the operation needs."""


def _log(log, *parts):
    if log is not None:
        log(" ".join(str(p) for p in parts))


def _items(raw_dir, seq, items=None):
    if items is None:
        if not os.path.isdir(raw_dir):
            raise SequenceError(f"capture folder not found: {raw_dir}")
        items = acl.inventory_raw(raw_dir)
    return [d for d in items if d.get("sequence") == int(seq)]


def scan_entry(raw_dir, seq, *, items=None):
    """``(entry_id, bin_path)`` of the scan captured in sequence ``seq``.

    Only the ``.proto`` metadata is needed; ``bin_path`` may not exist yet.
    """
    scans = [d for d in _items(raw_dir, seq, items) if d.get("kind") == "scan"]
    if not scans:
        raise SequenceError(f"sequence {seq}: no scan entry")
    scans.sort(key=lambda d: (d.get("timestamp") is None, d.get("entry_id") or 0))
    entry = int(scans[0]["entry_id"])
    return entry, os.path.join(raw_dir, f"dataentry_{entry}.bin")


def photo_entries(raw_dir, seq, *, items=None):
    """RGB photo entries (cameras 1-3) of a sequence, as from inventory_raw."""
    return [d for d in _items(raw_dir, seq, items)
            if d.get("kind") == "photo" and d.get("photo")
            and d["photo"].get("cam_id") in (1, 2, 3)]


def thermal_entries(raw_dir, seq, *, items=None):
    """Thermal frame entries (camera 4) of a sequence."""
    return [d for d in _items(raw_dir, seq, items)
            if d.get("kind") == "thermal" and d.get("photo")]


@dataclass
class Capture:
    """A decoded, filtered and coloured scan."""
    raw_dir: str
    sequence: int
    scan: int
    points: dict                      # X, Y, Z, I, row, col (normalised arrays)
    rgb: np.ndarray | None = None     # (N,3) uint8 from the photos
    thermal_rgb: np.ndarray | None = None
    colour_info: dict | None = None
    thermal_info: dict | None = None
    report: dict = field(default_factory=dict)

    def __len__(self):
        return int(len(self.points["X"]))

    @property
    def xyz(self):
        p = self.points
        return np.stack([p["X"], p["Y"], p["Z"]], axis=1).astype(np.float64)


def convert_sequence(raw_dir, seq, *, colour=True, thermal=False, blend=True,
                     auto_neutral=False, preset=DEFAULT_PRESET,
                     range_min=None, range_max=None, hdr=False,
                     solve_gains=False, apply_distortion=True, log=None,
                     check_alignment=True, correct_alignment=False,
                     range_smoothing=True, signal_ranges=None):
    """Decode, filter and colour the scan of sequence ``seq``.

    The scan is decoded once; ``colour`` paints it from the RGB photos and
    ``thermal`` from the thermal frames (both may be set).  A requested
    colouring is skipped, with a log line, when the sequence has no such
    images.  ``range_min``/``range_max`` (metres) override the preset's range
    limits.  A scan whose two halves do not match is reported in the log
    (``check_alignment``); ``correct_alignment`` tries to put it right.
    ``range_smoothing`` averages each range with similar neighbours, as the
    newer kind of reference export does, and ``signal_ranges`` makes the range
    offset follow the signal strength.  Both are on here, unlike in the
    lower-level :func:`blk360tool.pipeline.convert_raw_capture`, which see;
    ``range_smoothing=False`` gives the ranges as measured.
    """
    raw_dir = os.fspath(raw_dir)
    items = acl.inventory_raw(raw_dir) if os.path.isdir(raw_dir) else None
    entry, bin_path = scan_entry(raw_dir, seq, items=items)
    if not os.path.exists(bin_path):
        raise SequenceError(f"sequence {seq}: scan data {os.path.basename(bin_path)} "
                            "is missing")
    overrides = {}
    if range_min is not None:
        overrides["range_min"] = float(range_min)
    if range_max is not None:
        overrides["range_max"] = float(range_max)
    meta = next((d for d in _items(raw_dir, seq, items)
                 if d.get("kind") == "scan" and d.get("entry_id") == entry), {})
    complete = meta.get("complete", True)
    if not complete:
        _log(log, f"scan {entry} was cut short; converting what was recorded")
    _log(log, f"decoding scan {entry}"
              + (" and smoothing its ranges" if range_smoothing else ""))
    try:
        pts, report = PL.convert_raw_capture(
            bin_path, seq=int(seq), scan=entry, raw_dir=raw_dir,
            preset=preset, filters=overrides or None,
            check_alignment=check_alignment,
            correct_alignment=correct_alignment,
            range_smoothing=range_smoothing, signal_ranges=signal_ranges)
    except ValueError as exc:
        if "no type-9 payloads" in str(exc):
            why = "was cut short before it recorded any" if not complete else "holds no"
            raise SequenceError(f"sequence {seq}: scan {entry} {why} points") from exc
        raise
    for warning in report.get("warnings") or ():
        _log(log, f"warning: {warning}")
    if report.get("filter"):
        f = report["filter"]
        _log(log, f"{f.get('output_count', len(pts['X']))} points kept of "
                  f"{f.get('input_count', '?')}")
    if len(pts["X"]) == 0:
        raise SequenceError(f"sequence {seq}: no points left after filtering")
    cap = Capture(raw_dir, int(seq), entry, pts, report=report)
    xyz = cap.xyz
    if colour:
        if photo_entries(raw_dir, seq, items=items):
            _log(log, "colouring from the photos")
            cap.rgb, cap.colour_info = PL.photo_point_colours(
                xyz, seq, raw_dir, items=items, hdr=hdr, solve_gains=solve_gains,
                auto_neutral=auto_neutral, apply_distortion=apply_distortion,
                blend=blend)
        else:
            _log(log, "no photos in this sequence; points stay uncoloured")
    if thermal:
        if thermal_entries(raw_dir, seq, items=items):
            _log(log, "colouring from the thermal frames")
            cap.thermal_rgb, cap.thermal_info = PL.thermal_point_colours(
                xyz, seq, raw_dir, items=items)
        else:
            _log(log, "no thermal frames in this sequence")
    return cap


def write_e57(capture, out_path, *, thermal=False, name=None, metadata=True):
    """Write ``capture`` as an E57 file coloured from the photos, or from the
    thermal frames with ``thermal=True``.  Returns the writer's info dict."""
    pts = dict(capture.points)
    rgb = capture.thermal_rgb if thermal else capture.rgb
    if thermal and rgb is None:
        raise SequenceError(f"sequence {capture.sequence}: no thermal colours")
    if rgb is None:
        rgb = np.zeros((len(capture), 3), dtype=np.uint8)
    pts["R"], pts["G"], pts["B"] = (rgb[:, c].astype(np.uint8) for c in range(3))
    template = None
    if metadata:
        from .metadata import build_e57_template
        template = build_e57_template(
            raw_dir=capture.raw_dir, seq=capture.sequence, scan=capture.scan,
            name=name,
            colour_info=None if thermal else capture.colour_info,
            thermal_info=capture.thermal_info if thermal else None,
            points_total=len(capture))
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    return core.write_points_e57(os.fspath(out_path), pts, xml_template_bytes=template,
                                 scan_name=name)


def _available_photos(raw_dir, seq):
    """``(all items, the sequence's photos whose data is there)``."""
    items = acl.inventory_raw(raw_dir) if os.path.isdir(raw_dir) else []
    photos = [d for d in photo_entries(raw_dir, seq, items=items)
              if os.path.exists(os.path.join(raw_dir, f"dataentry_{d['entry_id']}.bin"))]
    if not photos:
        raise SequenceError(f"sequence {seq}: no photos available")
    if not os.path.exists(os.path.join(raw_dir, f"datasequence_{int(seq)}.proto")):
        raise SequenceError(f"sequence {seq}: no camera calibration")
    return items, photos


def paint_points(raw_dir, seq, xyz, *, blend=True, auto_neutral=False,
                 hdr=False, apply_distortion=True):
    """Colour arbitrary (N,3) scanner-frame points from the sequence's photos.

    Only the photos' ``.proto``/``.bin`` files and the ``datasequence``
    proto are needed, not the scan.  Returns ``(rgb uint8 (N,3), covered
    bool (N,))``.
    """
    raw_dir = os.fspath(raw_dir)
    _all, photos = _available_photos(raw_dir, seq)
    coverage = []
    rgb, _info = PL.photo_point_colours(
        np.asarray(xyz, dtype=np.float64), seq, raw_dir, items=photos, hdr=hdr,
        auto_neutral=auto_neutral, apply_distortion=apply_distortion,
        blend=blend, coverage=coverage)
    return rgb, coverage[0]


# Distance (m) at which the photos are joined when the scan is not there.
PANORAMA_DISTANCE = 10.0


def panorama(raw_dir, seq, *, width=4096, level=True, hdr=True,
             auto_neutral=True, use_scan=True, cache_dir=None, info=None):
    """Panorama of the sequence's photos, as seen from the scanner.

    Returns ``(rgb uint8 (width/2, width, 3), covered bool (width/2, width))``;
    the picture is not mirrored and, with ``level`` and an IMU entry, level.
    Colours are finished like those of :func:`convert_sequence`.

    With ``use_scan`` and the scan's data file the photos are joined at the
    distances the scanner measured, so near objects are not doubled; the
    distances are cached in ``cache_dir``.  Otherwise, as in a preview before
    the scan is downloaded, or when the scan cannot be read (with a warning),
    everything counts as ``PANORAMA_DISTANCE`` away.
    ``info`` (a dict) receives the report of ``render_panorama`` and
    ``scan_distances``, whether the scan was used.
    """
    from .panorama import load_or_build_depth_grid_from_raw, render_panorama
    raw_dir = os.fspath(raw_dir)
    items, photos = _available_photos(raw_dir, seq)
    grid = None
    if use_scan:
        try:
            entry, bin_path = scan_entry(raw_dir, seq, items=items)
        except SequenceError:
            bin_path = None
        if bin_path is not None and os.path.exists(bin_path):
            try:
                grid, _path = load_or_build_depth_grid_from_raw(
                    raw_dir, seq, entry, cache_dir=cache_dir)
            except Exception as exc:        # an aborted or damaged scan
                warnings.warn(f"{os.path.basename(bin_path)}: no distances for "
                              f"the panorama ({exc})", stacklevel=2)
    measured = grid is not None
    if not measured:
        grid = np.full((2, 4), PANORAMA_DISTANCE, dtype=np.float32)
    rgb, covered, report = render_panorama(
        acl.parse_datasequence_proto(
            os.path.join(raw_dir, f"datasequence_{int(seq)}.proto")),
        photos, raw_dir, width=int(width), height=int(width) // 2, hdr=hdr,
        neutral="auto" if auto_neutral else None, depth_grid=grid,
        rotation=level_rotation(raw_dir, seq) if level else None)
    if info is not None:
        info.update(report, scan_distances=measured)
    return rgb, covered


def tilt(raw_dir, seq):
    """``(tiltX, tiltY)`` in radians from the sequence's (last) IMU entry, or
    None when there is none."""
    from .metadata import _is_imu_item, _parse_imu_proto
    imus = sorted((d for d in _items(raw_dir, seq) if _is_imu_item(d)),
                  key=lambda d: d.get("entry_id") or 0, reverse=True)
    for d in imus:
        try:
            imu = _parse_imu_proto(os.path.join(raw_dir, d["file"]))
        except (OSError, ValueError, IndexError):
            continue
        if imu.get("tiltX") is not None and imu.get("tiltY") is not None:
            return float(imu["tiltX"]), float(imu["tiltY"])
    return None


def quaternion_matrix(w, x, y, z):
    """3x3 rotation matrix of a unit quaternion (w, x, y, z)."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def level_rotation(raw_dir, seq):
    """Rotation matrix scanner frame -> gravity-levelled frame, or None when
    the sequence has no IMU tilt."""
    from .metadata import pose_quaternion
    t = tilt(raw_dir, seq)
    if t is None:
        return None
    return quaternion_matrix(*pose_quaternion(*t))


__all__ = [
    "Capture", "SequenceError", "DEFAULT_PRESET", "scan_entry", "photo_entries",
    "thermal_entries", "convert_sequence", "write_e57", "paint_points", "panorama",
    "PANORAMA_DISTANCE", "tilt",
    "quaternion_matrix", "level_rotation",
]
