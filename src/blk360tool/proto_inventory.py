"""Field inventory of the raw side files, and the values the other parsers skip.

Two independent things live here:

* :func:`survey_messages` / :func:`field_inventory` list every protobuf field
  path that occurs in the ``dataentry_*.proto`` and ``datasequence_*.proto``
  files without a schema, and say for each one whether blk360tool reads it
  (:data:`FIELDS`).  A path that is not in the table is reported as ``new``,
  so captures from another firmware show their extra fields at once.
* :func:`read_entry_extras`, :func:`read_sequence_extras`,
  :func:`scan_container_summary` and :func:`collect_extras` return the values
  that :mod:`blk360tool.colour`, :mod:`blk360tool.metadata` and
  :mod:`blk360tool.raw` do not extract, as plain Python types.

Everything was worked out from capture bytes and reference E57 files; the
evidence and confidence of each name is in
``docs/development/PROTO_COVERAGE.md``.  Values whose meaning is not
established are named by position (``entry_f7_7`` = field 7, sub-field 7 of a
dataentry file).
"""
from __future__ import annotations

import glob
import math
import os
import struct

from .proto import parse_proto

__all__ = [
    "FIELDS",
    "ENCODER_CLOCK_HZ",
    "classify_blobs",
    "survey_messages",
    "field_inventory",
    "read_entry_extras",
    "read_sequence_extras",
    "scan_container_summary",
    "collect_extras",
]

# Ticks per second of the encoder / point clock.  Measured 98.6 +- 1.5 MHz from
# entry timestamps against encoder spans of 36 scans; taken as 100 MHz.
ENCODER_CLOCK_HZ = 1.0e8

# One type-9 record holds 8192 points; unpacked it counts as this many bytes in
# the sequence's scan byte counters (6 per point + 6).
_UNPACKED_TYPE9_BYTES = 8192 * 6 + 6

_MAX_FIELD = 100          # larger field numbers mean "not a message"
_MAX_REPEAT_IDS = 16


# ---------------------------------------------------------------------------
# Coverage table: {group: {path: (name, state, reader)}}
#
# state: "used"   read and used in a conversion or in written metadata
#        "read"   read into a dict, but nothing uses it
#        "unread" read by nothing outside this module
# ---------------------------------------------------------------------------

_ENTRY = "colour.parse_dataentry_proto"
_SEQ = "colour.parse_datasequence_proto"
_SEQX = "metadata._parse_sequence_extras"
_CAL = "scanner_calibration"

_COMMON = {
    "1": ("completion code (2 complete, 4 cut short)", "used", _ENTRY),
    "2": ("entry type (1 scan, 2 image, 3 IMU)", "used", _ENTRY),
    "3": ("entry id", "used", _ENTRY),
    "4": ("sequence number", "used", _ENTRY),
    "5": ("time, Unix seconds", "used", _ENTRY),
}

_SETTINGS = {
    "1": ("image mode code", "unread", None),
    "2": ("image format code", "unread", None),
    "3": ("exposures per position", "unread", None),
    "7": ("unknown, constant 92", "unread", None),
    "8": ("unknown, constant 1", "unread", None),
    "9": ("unknown, constant 1", "unread", None),
    "11": ("exposure ratio of the bracket", "unread", None),
    "13.1": ("emissivity setting code", "unread", None),
    "13.2": ("scene emissivity", "unread", None),
}

_DEVICE = {
    "1.1": ("device name", "unread", None),
    "1.2": ("serial number", "unread", None),
    "1.3": ("unknown, '850000'", "unread", None),
    "2.1": ("kernel version", "unread", None),
    "2.2": ("firmware version", "unread", None),
    **{f"2.{k}": ("component version", "unread", None) for k in range(3, 10)},
    **{f"3.{k}": ("hardware revision", "unread", None) for k in range(1, 9)},
    "4.1": ("unknown, 1 when present", "unread", None),
}


def _under(prefix, table, **changes):
    out = {f"{prefix}.{k}": v for k, v in table.items()}
    for key, value in changes.items():
        out[f"{prefix}.{key[1:].replace('_', '.')}"] = value
    return out


_IMAGE = {
    **_COMMON,
    "6": ("unpacked image size, bytes", "read", _ENTRY),
    **_under("7", _SETTINGS,
             _7=("unknown, constant 92", "read", _ENTRY + " (as unknown_7_7)"),
             _13_1=("emissivity setting code", "read", _ENTRY),
             _13_2=("scene emissivity", "read", _ENTRY)),
    "7.4": ("metered exposure, microseconds", "unread", None),
    "7.6.1": ("camera id", "used", _ENTRY),
    "7.6.2": ("sensor width", "read", _ENTRY),
    "7.6.3": ("sensor height", "read", _ENTRY),
    "7.6.4": ("head azimuth, rad", "used", _ENTRY),
    "7.6.8": ("white balance R", "used", _ENTRY),
    "7.6.9": ("white balance G", "used", _ENTRY),
    "7.6.10": ("white balance B", "used", _ENTRY),
    "7.6.11": ("exposure, microseconds", "used", _ENTRY),
}

FIELDS = {
    "scan": {
        **_COMMON,
        "6": ("size of the .bin file", "used", _ENTRY),
        "8.1": ("density code (1: 5400, 2: 1800 columns)", "read", _ENTRY),
        "8.2": ("unknown, constant 1", "read", _ENTRY),
        "8.3.1": ("mirror turns recorded", "used", _ENTRY),
        "8.3.2": ("shots per mirror turn", "used", _ENTRY),
        "8.3.4": ("head angle at the end, rad", "read", _ENTRY),
        "8.3.6": ("constant 2*pi", "read", _ENTRY),
        "8.3.7": ("unknown, constant 1", "read", _ENTRY),
    },
    "photo": _IMAGE,
    "thermal": {
        **_IMAGE,
        "7.6.6": ("thermal camera temperature a, deg C", "read", _ENTRY),
        "7.6.7": ("thermal camera temperature b, deg C", "read", _ENTRY),
    },
    "imu": {
        **_COMMON,
        "9.1": ("tilt X, rad", "used", "metadata._parse_imu_proto"),
        "9.2": ("tilt Y, rad", "used", "metadata._parse_imu_proto"),
    },
    "sequence": {
        "1": ("sequence number", "used", _SEQ),
        "2.1": ("start, Unix seconds", "used", _SEQX),
        "2.2": ("start, nanoseconds", "used", _SEQX),
        "3.1": ("end, Unix seconds", "used", _SEQX),
        "3.2": ("end, nanoseconds", "used", _SEQX),
        "4.1": ("unknown time 40-57 ms before start, Unix seconds",
                "unread", None),
        "4.2": ("same, nanoseconds", "unread", None),
        "6": ("photos planned", "unread", None),
        "7": ("photos recorded", "unread", None),
        "8": ("thermal frames planned", "unread", None),
        "9": ("thermal frames recorded", "unread", None),
        "10": ("scan bytes planned, unpacked", "unread", None),
        "11": ("scan bytes recorded, unpacked", "unread", None),
        "12": ("status code (7 complete)", "unread", None),
        "13.1.1": ("camera id", "used", _SEQ),
        "13.1.2.2": ("camera pose, 4x4 float32", "used", _SEQ),
        "13.1.2.3": ("projection matrix, 4x4 float32", "used", _SEQ),
        "13.1.2.4": ("lens parameters, 10 float32", "used", _SEQ),
        "13.1.2.5": ("unknown, 16 float32, same for all cameras",
                     "read", _SEQ),
        "13.1.2.6": ("table with one byte per sensor column", "used", _SEQ),
        "13.1.2.7": ("vignetting grid, 6 + 24x32x3 float32", "used", _SEQ),
        "13.1.2.9": ("colour matrix, 4x4 float32", "used", _SEQ),
        "13.2": ("unknown, constant 2", "unread", None),
        "13.3": ("camera calibration: serial number", "unread", None),
        "13.4.1": ("camera calibration: Unix seconds", "unread", None),
        "13.5": ("camera calibration: version text", "unread", None),
        **_under("13.6", _DEVICE),
        "13.7": ("empty", "unread", None),
        # names and use as in docs/development/FORMAT.md, "Scanner calibration"
        "14.1.1.1": ("beam direction m1, rad", "used", _CAL),
        "14.1.1.2": ("beam direction m2, rad", "used", _CAL),
        "14.1.1.3": ("mirror angle, rad", "used", _CAL),
        "14.1.1.4": ("mirror axis to head axis, rad", "used", _CAL),
        "14.1.1.5": ("mirror zero, rad", "used", _CAL),
        **{f"14.1.2.{11 + p}.{k}": (f"{name}, parity {p}", "used", _CAL)
           for p in (0, 1)
           for k, name in ((2, "base distance, m"),
                           (3, "range step per gain mode"),
                           (4, "cyclic range table, x"),
                           (5, "cyclic range table, y"))},
        "14.1.3.2": ("beam offset forward, m", "used", _CAL),
        "14.1.3.3": ("beam offset up, m", "used", _CAL),
        "14.1.5.3": ("clock delay, mean mirror speed, ticks", "used", _CAL),
        "14.1.5.5": ("clock delay, single shots, ticks", "used", _CAL),
        "14.3": ("scanner calibration: serial number", "unread", None),
        "14.4.1": ("scanner calibration: Unix seconds", "unread", None),
        "14.5": ("scanner calibration: version text", "unread", None),
        **_under("15", _DEVICE,
                 _1_1=("device name", "used", _SEQ),
                 _1_2=("serial number", "used", _SEQ),
                 _2_1=("kernel version", "read", _SEQ),
                 _2_2=("firmware version", "used", _SEQ),
                 _3_6=("hardware revision", "used", _SEQX)),
        **_under("16", _SETTINGS),
        "18": ("setup name", "used", _SEQ),
    },
}

# The rest of field 14 is the scanner calibration record that every scan .bin
# also carries (record type 7); it belongs to blk360tool.scanner_calibration.
_CALIBRATION_PREFIX = "14."


# ---------------------------------------------------------------------------
# Schema-less survey
# ---------------------------------------------------------------------------


def _try_message(blob):
    """Parsed fields if ``blob`` is a well-formed message, else None."""
    try:
        fields = parse_proto(blob)
    except (ValueError, IndexError):
        return None
    if not fields or any(f > _MAX_FIELD for f, _w, _v in fields):
        return None
    return fields


def _plausible(x, low=1e-12, high=1e9):
    return x == 0.0 or (math.isfinite(x) and low < abs(x) < high)


def _unpack(blob, code, width):
    return struct.unpack(f"<{len(blob) // width}{code}", blob)


def _is_packed_varint(blob):
    """Whether ``blob`` splits into whole varints (always true below 0x80)."""
    run = 0
    for c in blob:
        run = run + 1 if c & 0x80 else 0
        if run > 9:
            return False
    return run == 0


def classify_blobs(blobs):
    """Decide what the length-delimited values of one field path are.

    All values seen at a path are judged together, which settles most of the
    ambiguity of the wire format.  Returns ``(kind, alternatives)``: ``kind``
    is ``empty``, ``string``, ``message``, ``float32``, ``float64`` or
    ``bytes``; ``alternatives`` lists the other readings that also fit.
    """
    full = [b for b in blobs if b]
    if not full:
        return "empty", []
    fits = []
    if all(all(32 <= c < 127 for c in b) for b in full):
        fits.append("string")
    parsed = [_try_message(b) for b in full]
    if all(p is not None for p in parsed):
        wires = {}
        for p in parsed:
            for f, w, _v in p:
                wires.setdefault(f, set()).add(w)
        if all(len(w) == 1 for w in wires.values()):
            fits.append("message")
    for kind, code, width in (("float32", "f", 4), ("float64", "d", 8)):
        if all(len(b) % width == 0
               and all(_plausible(x) for x in _unpack(b, code, width))
               for b in full):
            fits.append(kind)
    if not fits and all(_is_packed_varint(b) for b in full):
        return "bytes", ["packed varints"]
    fits.append("bytes")
    return fits[0], fits[1:]


def _repeat_ids(parents):
    """Ids (field 1) when a repeated message is a keyed list, else None.

    ``parents`` is a list of lists of blobs, one list per parent message.  The
    ids must be distinct within every parent and the same set in all of them.
    """
    if not any(len(p) > 1 for p in parents):
        return None
    seen = None
    for blobs in parents:
        ids = []
        for b in blobs:
            first = next((v for f, w, v in _try_message(b) or ()
                          if f == 1 and w == 0), None)
            if first is None:
                return None
            ids.append(first)
        if len(set(ids)) != len(ids) or len(ids) > _MAX_REPEAT_IDS:
            return None
        if seen is not None and set(ids) != seen:
            return None
        seen = set(ids)
    return sorted(seen)


def _row(path, wire, kind, items, *, alternatives=()):
    """One inventory row; ``items`` is a list of ``(source, value)``."""
    values = [v for _s, v in items]
    row = {
        "path": path,
        "wire": wire,
        "kind": kind,
        "alternatives": list(alternatives),
        "count": len(values),
        "sources": len({s for s, _v in items}),
        "lengths": None,
        "min": None,
        "max": None,
        "distinct": len(set(values)),
        "constant": len(set(values)) == 1,
        "example": values[0],
    }
    if wire == 2:
        row["lengths"] = sorted({len(v) for v in values})
        numbers = []
        if kind in ("float32", "float64"):
            code, width = ("f", 4) if kind == "float32" else ("d", 8)
            arrays = [_unpack(v, code, width) for v in values]
            row["example"] = list(arrays[0])
            numbers = [x for a in arrays for x in a]
        elif kind == "bytes":
            row["example"] = list(values[0][:16])
            numbers = [x for v in values for x in v]
        elif kind == "string":
            row["example"] = values[0].decode("ascii")
        elif kind in ("message", "empty"):
            row["example"] = None
    else:
        numbers = values
    if numbers:
        row["min"], row["max"] = min(numbers), max(numbers)
    return row


def survey_messages(messages):
    """List every field path in a collection of similar messages.

    ``messages`` is a list of ``bytes`` (or ``(source, bytes)`` pairs).  The
    returned rows are dicts with ``path`` (``"7.6.4"``; list items that carry
    their own id in field 1 become ``"13.1[3].2.6"``), ``wire``, ``kind``,
    ``alternatives``, ``count``, ``sources``, ``lengths``, ``min``, ``max``,
    ``distinct``, ``constant`` and ``example``.
    """
    pairs = [m if isinstance(m, tuple) else (i, m)
             for i, m in enumerate(messages)]
    rows = []
    _survey(pairs, "", rows)
    return rows


def _survey(pairs, prefix, rows):
    fields = {}
    for parent, (source, blob) in enumerate(pairs):
        for f, w, v in parse_proto(blob):
            fields.setdefault((f, w), []).append((parent, source, v))
    for (f, w), found in sorted(fields.items()):
        path = f"{prefix}.{f}" if prefix else str(f)
        items = [(s, v) for _p, s, v in found]
        if w == 0:
            rows.append(_row(path, w, "varint", items))
        elif w in (1, 5):
            code, icode, name, iname = (("<d", "<Q", "float64", "fixed64")
                                        if w == 1 else
                                        ("<f", "<I", "float32", "fixed32"))
            as_float = [(s, struct.unpack(code, v)[0]) for s, v in items]
            if all(_plausible(x) for _s, x in as_float):
                rows.append(_row(path, w, name, as_float))
            else:
                rows.append(_row(path, w, iname,
                                 [(s, struct.unpack(icode, v)[0])
                                  for s, v in items]))
        else:
            kind, other = classify_blobs([v for _s, v in items])
            rows.append(_row(path, w, kind, items, alternatives=other))
            if kind != "message":
                continue
            parents = {}
            for p, _s, v in found:
                parents.setdefault(p, []).append(v)
            full = [(s, v) for s, v in items if v]
            ids = _repeat_ids(list(parents.values()))
            if ids is None:
                _survey(full, path, rows)
            else:
                for i in ids:
                    _survey([(s, v) for s, v in full
                             if _first(parse_proto(v), 1, 0) == i],
                            f"{path}[{i}]", rows)


def _first(fields, num, wire, default=None):
    for f, w, v in fields:
        if f == num and w == wire:
            return v
    return default


def _message(fields, num):
    """Sub-message ``num`` as parsed fields ([] when absent or damaged)."""
    blob = _first(fields, num, 2)
    if not blob:
        return []
    return _try_message(blob) or []


def _f32(fields, num):
    v = _first(fields, num, 5)
    return None if v is None else float(struct.unpack("<f", v)[0])


def _text(fields, num):
    v = _first(fields, num, 2)
    return None if v is None else v.decode("utf-8", errors="replace")


def _entry_group(fields):
    subtype = _first(fields, 2, 0)
    if subtype == 1:
        return "scan"
    if subtype == 3:
        return "imu"
    if subtype == 2:
        camera = _first(_message(_message(fields, 7), 6), 1, 0)
        return "thermal" if camera == 4 else "photo"
    return "other"


def _plain_path(path):
    """Path without list ids: ``13.1[3].2.6`` -> ``13.1.2.6``."""
    return ".".join(p.split("[", 1)[0] for p in path.split("."))


def _coverage(group, row):
    plain = _plain_path(row["path"])
    hit = FIELDS.get(group, {}).get(plain)
    if hit is not None:
        return hit
    if row["kind"] == "message":
        return ("", "message", None)
    if group == "sequence" and plain.startswith(_CALIBRATION_PREFIX):
        return ("type-7 scanner calibration record, meaning unknown",
                "unread", None)
    return ("", "new", None)


def field_inventory(raw_dir):
    """Survey all side files of a capture folder against :data:`FIELDS`.

    Returns ``{group: rows}`` for the groups ``scan``, ``photo``, ``thermal``,
    ``imu``, ``sequence`` and ``other`` that occur.  Rows are those of
    :func:`survey_messages` plus ``name``, ``state`` and ``reader``; ``state``
    is ``used``, ``read``, ``unread``, ``message`` for containers, or ``new``
    for a path that is not in the table.  Files that are not valid messages
    are listed under ``"damaged"``.
    """
    groups, damaged = {}, []
    for pattern in ("dataentry_*.proto", "datasequence_*.proto"):
        for path in sorted(glob.glob(os.path.join(os.fspath(raw_dir), pattern))):
            name = os.path.basename(path)
            with open(path, "rb") as f:
                blob = f.read()
            fields = _try_message(blob)
            if fields is None:
                damaged.append(name)
                continue
            group = ("sequence" if name.startswith("datasequence_")
                     else _entry_group(fields))
            groups.setdefault(group, []).append((name, blob))
    out = {}
    for group, messages in groups.items():
        rows = survey_messages(messages)
        for row in rows:
            row["name"], row["state"], row["reader"] = _coverage(group, row)
        out[group] = rows
    if damaged:
        out["damaged"] = damaged
    return out


# ---------------------------------------------------------------------------
# Values that the other parsers skip
# ---------------------------------------------------------------------------


def _load(source):
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    with open(source, "rb") as f:
        return f.read()


def _time(fields, num):
    sub = _message(fields, num)
    sec = _first(sub, 1, 0)
    return None if sec is None else sec + _first(sub, 2, 0, 0) / 1e9


def _photo_settings(fields, prefix):
    """The settings block shared by image entries and sequences."""
    emissivity = _message(fields, 13)
    return {
        "mode_code": _first(fields, 1, 0),
        "format_code": _first(fields, 2, 0),
        "exposures": _first(fields, 3, 0, 1),
        "exposure_ratio": _f32(fields, 11),
        "emissivity_code": _first(emissivity, 1, 0),
        "scene_emissivity": _f32(emissivity, 2),
        f"{prefix}_7": _first(fields, 7, 0),
        f"{prefix}_8": _first(fields, 8, 0),
        f"{prefix}_9": _first(fields, 9, 0),
    }


def read_entry_extras(source):
    """Extra values of one ``dataentry_<id>.proto`` (path or bytes).

    Always has ``group``, ``entry_id``, ``sequence``, ``time_unix``,
    ``completion_code`` and ``complete``.  Scans add ``scan``, images add
    ``image``.  Raises ``ValueError`` when the data is not a message.
    """
    fields = _try_message(_load(source))
    if fields is None:
        raise ValueError("not a dataentry message")
    group = _entry_group(fields)
    code = _first(fields, 1, 0)
    out = {
        "group": group,
        "entry_id": _first(fields, 3, 0),
        "sequence": _first(fields, 4, 0),
        "time_unix": _first(fields, 5, 0),
        "completion_code": code,
        "complete": None if code is None else code == 2,
    }
    if group == "scan":
        geometry = _message(fields, 8)
        grid = _message(geometry, 3)
        out["scan"] = {
            "density_code": _first(geometry, 1, 0),
            "turns": _first(grid, 1, 0, 0),
            "shots_per_turn": _first(grid, 2, 0),
            "end_head_angle": _f32(grid, 4),
            "entry_f8_2": _first(geometry, 2, 0),
            "entry_f8_3_7": _first(grid, 7, 0),
        }
    elif group in ("photo", "thermal"):
        block = _message(fields, 7)
        camera = _message(block, 6)
        image = _photo_settings(block, "entry_f7")
        image.update({
            "camera": _first(camera, 1, 0),
            "metered_exposure_us": _first(block, 4, 0),
            "exposure_us": _first(camera, 11, 0),
        })
        if group == "thermal":
            image["camera_temperature_a_c"] = _f32(camera, 6)
            image["camera_temperature_b_c"] = _f32(camera, 7)
        out["image"] = image
    return out


def _device(fields):
    """Device block: identity, component versions, hardware revisions."""
    ident = _message(fields, 1)
    software = _message(fields, 2)
    hardware = _message(fields, 3)
    return {
        "name": _text(ident, 1),
        "serial": _text(ident, 2),
        "device_f1_3": _text(ident, 3),
        "kernel": _text(software, 1),
        "firmware": _text(software, 2),
        "component_versions": {f: v.decode("utf-8", errors="replace")
                               for f, w, v in software if w == 2 and f > 2},
        "hardware_revisions": {f: v.decode("utf-8", errors="replace")
                               for f, w, v in hardware if w == 2},
    }


def read_sequence_extras(source):
    """Extra values of one ``datasequence_<seq>.proto`` (path or bytes).

    Counters and times are None when the file does not have them (a sequence
    without photos has no photo counters).  ``scan_fraction`` is the recorded
    share of the planned point data.  Of the scanner calibration record (field
    14) only serial, time and version are returned; its constants are read by
    :mod:`blk360tool.scanner_calibration`.
    """
    fields = _try_message(_load(source))
    if fields is None:
        raise ValueError("not a datasequence message")
    status = _first(fields, 12, 0)
    planned, recorded = _first(fields, 10, 0), _first(fields, 11, 0)
    settings = _message(fields, 16)
    out = {
        "sequence": _first(fields, 1, 0),
        "setup": _text(fields, 18),
        "start_unix": _time(fields, 2),
        "end_unix": _time(fields, 3),
        "sequence_f4_unix": _time(fields, 4),
        "status_code": status,
        "complete": None if status is None else status == 7,
        "photos_planned": _first(fields, 6, 0),
        "photos_recorded": _first(fields, 7, 0),
        "thermal_planned": _first(fields, 8, 0),
        "thermal_recorded": _first(fields, 9, 0),
        "scan_bytes_planned": planned,
        "scan_bytes_recorded": recorded,
        "scan_fraction": ((recorded or 0) / planned if planned else None),
        "image_settings": (_photo_settings(settings, "sequence_f16")
                           if settings else None),
        "device": _device(_message(fields, 15)),
        "camera_calibration": None,
        "scanner_calibration": None,
    }
    calibration = _message(fields, 13)
    if calibration:
        tables = {}
        for f, w, v in calibration:
            if f != 1 or w != 2:
                continue
            camera = _try_message(v) or []
            table = _first(_message(camera, 2), 6, 2)
            if table is not None:
                tables[_first(camera, 1, 0)] = list(table)
        out["camera_calibration"] = {
            "serial": _text(calibration, 3),
            "time_unix": _first(_message(calibration, 4), 1, 0),
            "version": _text(calibration, 5),
            "device": _device(_message(calibration, 6)),
            "sequence_f13_2": _first(calibration, 2, 0),
            "column_tables": tables,
        }
    calibration = _message(fields, 14)
    if calibration:
        out["scanner_calibration"] = {
            "serial": _text(calibration, 3),
            "time_unix": _first(_message(calibration, 4), 1, 0),
            "version": _text(calibration, 5),
        }
    return out


def scan_container_summary(bin_path):
    """Record counts, sizes and header readings of a scan ``.bin``.

    Reads record headers and a few payloads only, no points.  ``records`` maps
    the record type to ``count``, ``payload_bytes`` and ``flags`` (the three
    bytes after the type, as hex).  ``unpacked_bytes`` equals the sequence's
    ``scan_bytes_recorded`` when the file is whole.  ``trailing_bytes`` is not
    0 for a truncated file.  ``temperature_c`` and ``detector_reading`` are
    the two floats of record 8; ``point_seconds`` is the time the recorded
    points took.
    """
    size = os.path.getsize(bin_path)
    records, pos = {}, 0
    header = {}
    first9 = last9 = None
    with open(bin_path, "rb") as f:
        while pos + 8 <= size:
            f.seek(pos)
            head = f.read(8)
            kind, length = head[0], struct.unpack_from("<I", head, 4)[0]
            if pos + 8 + length > size:
                break
            rec = records.setdefault(
                kind, {"count": 0, "payload_bytes": 0, "flags": set()})
            rec["count"] += 1
            rec["payload_bytes"] += length
            rec["flags"].add(head[1:4].hex())
            if kind in (6, 8) and kind not in header:
                header[kind] = f.read(length)
            elif kind == 9 and length >= 5:
                ticks = int.from_bytes(f.read(5), "little") >> 4
                first9 = ticks if first9 is None else first9
                last9 = ticks
            pos += 8 + length
    for rec in records.values():
        rec["flags"] = sorted(rec["flags"])
    points = records.get(9, {"count": 0, "payload_bytes": 0})
    n = points["count"]
    out = {
        "size": size,
        "trailing_bytes": size - pos,
        "records": records,
        "shots": n * 8192,
        "unpacked_bytes": (pos - points["payload_bytes"]
                           + n * _UNPACKED_TYPE9_BYTES),
        "point_seconds": None,
        "temperature_c": None,
        "detector_reading": None,
        "record6": None,
    }
    if n > 1:
        # first..last record start covers n - 1 records
        out["point_seconds"] = ((last9 - first9) * n / (n - 1)
                                / ENCODER_CLOCK_HZ)
    if len(header.get(8, b"")) >= 16:
        out["temperature_c"], out["detector_reading"] = (
            float(x) for x in struct.unpack_from("<ff", header[8], 8))
    if len(header.get(6, b"")) >= 8:
        out["record6"] = list(struct.unpack_from("<II", header[6]))
    return out


def collect_extras(raw_dir, seq):
    """All extra values of a sequence: its own, its entries', its scan file's.

    Returns ``{"sequence": ..., "entries": [...], "scan_container": ...,
    "warnings": [...]}``.  ``scan_container`` is None when the scan ``.bin``
    is not there.  Warnings are plain sentences about things that affect how
    the data can be used: an incomplete sequence, a damaged scan file, or a
    thermal emissivity setting far from that of ordinary surfaces.
    """
    raw_dir = os.fspath(raw_dir)
    seq = int(seq)
    entries = []
    for path in glob.glob(os.path.join(raw_dir, "dataentry_*.proto")):
        try:
            entry = read_entry_extras(path)
        except (OSError, ValueError):
            continue
        if entry["sequence"] == seq:
            entries.append(entry)
    entries.sort(key=lambda e: e["entry_id"] or 0)
    path = os.path.join(raw_dir, f"datasequence_{seq}.proto")
    sequence = read_sequence_extras(path) if os.path.exists(path) else None

    container = None
    for entry in entries:
        if entry["group"] == "scan":
            bin_path = os.path.join(raw_dir, f"dataentry_{entry['entry_id']}.bin")
            if os.path.exists(bin_path):
                container = scan_container_summary(bin_path)
            break

    warnings = []
    if sequence is not None:
        if sequence["complete"] is False:
            share = sequence["scan_fraction"]
            warnings.append(
                f"sequence {seq} did not complete"
                + (f": {share:.0%} of the point data was recorded"
                   if share is not None else ""))
        recorded = sequence["scan_bytes_recorded"]
        if (container is not None and recorded is not None
                and container["unpacked_bytes"] != recorded):
            warnings.append(
                f"scan file holds {container['unpacked_bytes']} unpacked "
                f"bytes, the sequence lists {recorded}: the file is damaged "
                "or incomplete")
        emissivity = (sequence["image_settings"] or {}).get("scene_emissivity")
        if emissivity is not None and emissivity < 0.5:
            warnings.append(
                f"thermal frames were taken with emissivity {emissivity:.2f}: "
                "their values are not surface temperatures")
    return {"sequence": sequence, "entries": entries,
            "scan_container": container, "warnings": warnings}
