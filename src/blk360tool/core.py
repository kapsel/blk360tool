"""Core E57 tooling: discovery, inspection, filters, comparison and export.

The raw BLK360 type-9 decoder lives in :mod:`blk360tool.raw`.

Sections
--------
1. Raw/target discovery (dataentry_*.proto f3=scan, f4=seq, f6=bin size)
2. E57 inspection / verification (headers, XML, block structure, widths,
   payload round-trip)
3. Decode hook (oracle npz / target replay / synthetic / raw t9decode)
4. Point-cloud statistics and configurable filters
5. Produced-vs-target E57 comparison
6. Batch helpers

All functions return plain dicts / numpy arrays so they are easy to use
from the CLI (:mod:`blk360tool.cli`) or from another script.
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import re
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np

from .e57read import (
    clean_payload,
    clean_xml,
    iter_read_points,
    list_scans,
    parse_xml,
    read_header,
    read_points,
    read_points_stream,
    verify_page_checksums,
)
from .e57write import BLOCK_POINTS, build_payload, write_e57, write_e57_scans
from .filters import (
    REQUIRED_KEYS,
    _grid_key,
    _subset,
    _voxel_radius_mask,
    apply_duplicate_policy,
    apply_filters,
    default_filter_config,
    find_range_clusters,
    normalize_points,
    point_range,
    point_stats,
)

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

TARGET_RE = re.compile(r"^blk360_seq(\d+)_scan(\d+)(_thermal)?\.e57$")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _np_scalar(v):
    """Convert numpy scalar / array to JSON-friendly Python value."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, default=_json_default, sort_keys=False)


def save_json(path: str, obj) -> None:
    from .tools import atomic_output
    with atomic_output(path) as tmp:
        with open(tmp, "w") as f:
            f.write(to_json(obj) + "\n")


# ---------------------------------------------------------------------------
# 1. Protobuf side files and raw/target discovery
# ---------------------------------------------------------------------------


from .proto import parse_proto  # noqa: F401  (re-exported public helper)


def parse_dataentry_proto(path: str) -> dict:
    """Parse a raw/dataentry_N.proto side file.

    Known fields (see NOTES.md): f1=2, f2=1, f3=scan number, f4=sequence
    number, f5=timestamp, f6=.bin file size, f8=nested metadata.
    """
    with open(path, "rb") as f:
        fields = parse_proto(f.read())
    vals = {}
    for field, wire, value in fields:
        if wire == 0:
            vals[field] = value
        elif field == 8 and wire == 2:
            try:
                vals["f8"] = [
                    {"field": f, "wire": w,
                     "value": (v if w == 0 else v.hex() if isinstance(v, bytes) else v)}
                    for f, w, v in parse_proto(value)
                ]
            except Exception:
                vals["f8_raw_len"] = len(value)
        else:
            vals[f"f{field}_wire{wire}_len"] = len(value) if isinstance(value, (bytes, bytearray)) else None
    return {
        "f1": vals.get(1),
        "f2": vals.get(2),
        "scan": vals.get(3),
        "seq": vals.get(4),
        "timestamp": vals.get(5),
        "bin_size": vals.get(6),
        "f8": vals.get("f8"),
        "raw_fields": [(f, w) for f, w, _ in fields],
    }


def index_raw_entries(raw_dir: str = "raw") -> dict:
    """Index all dataentry_*.proto files and verify f6 == .bin size."""
    entries = []
    errors = []
    for proto_path in sorted(glob.glob(os.path.join(raw_dir, "dataentry_*.proto"))):
        stem = os.path.splitext(os.path.basename(proto_path))[0]
        bin_path = os.path.join(raw_dir, stem + ".bin")
        try:
            meta = parse_dataentry_proto(proto_path)
        except Exception as exc:
            errors.append({"proto": proto_path, "error": str(exc)})
            continue
        bin_exists = os.path.exists(bin_path)
        bin_size = os.path.getsize(bin_path) if bin_exists else None
        entries.append({
            "stem": stem,
            "proto_path": proto_path,
            "bin_path": bin_path,
            "bin_exists": bin_exists,
            "bin_size": bin_size,
            "scan": meta["scan"],
            "seq": meta["seq"],
            "timestamp": meta["timestamp"],
            "f6": meta["bin_size"],
            "f1": meta["f1"],
            "f2": meta["f2"],
            "f8": meta["f8"],
            "size_matches": (bin_size is not None and meta["bin_size"] == bin_size),
        })
    by_key = {}
    for e in entries:
        key = (e["seq"], e["scan"])
        by_key.setdefault(key, []).append(e)
    return {"entries": entries, "by_key": by_key, "errors": errors,
            "size_mismatches": [e for e in entries if not e["size_matches"]]}


def discover_pairs(target_dir: str = "target", raw_dir: str = "raw") -> dict:
    """Map every target E57 (normal + thermal) to its raw dataentry bin.

    Confirms all 33 pairs: target filename seq/scan must match the raw
    dataentry proto f4/f3, and f6 must equal the .bin file size.
    """
    raw = index_raw_entries(raw_dir)
    by_key = raw["by_key"]
    target_files = sorted(
        p for p in glob.glob(os.path.join(target_dir, "*.e57"))
        if TARGET_RE.match(os.path.basename(p))
    )
    scans = {}
    unmatched = []
    for path in target_files:
        m = TARGET_RE.match(os.path.basename(path))
        seq, scan, thermal = int(m.group(1)), int(m.group(2)), bool(m.group(3))
        rec = scans.setdefault((seq, scan), {
            "seq": seq, "scan": scan,
            "normal_path": None, "thermal_path": None,
            "raw_matches": [], "raw_bin": None, "raw_proto": None,
            "raw_size_matches": False,
        })
        rec["thermal_path" if thermal else "normal_path"] = path
        cands = by_key.get((seq, scan), [])
        rec["raw_matches"] = [c["stem"] for c in cands]
        if cands:
            # Prefer a candidate whose .bin size matches f6 and exists.
            good = [c for c in cands if c["bin_exists"] and c["size_matches"]]
            chosen = good[0] if good else cands[0]
            rec["raw_bin"] = chosen["bin_path"]
            rec["raw_proto"] = chosen["proto_path"]
            rec["raw_size_matches"] = bool(chosen["bin_exists"] and chosen["size_matches"])
            rec["raw_stem"] = chosen["stem"]
            rec["raw_meta"] = {k: chosen[k] for k in ("f1", "f2", "scan", "seq",
                                                       "timestamp", "f6", "bin_size")}
        else:
            unmatched.append({"seq": seq, "scan": scan, "path": path})

    pairs = sorted(scans.values(), key=lambda r: (r["seq"], r["scan"]))
    complete_pairs = [p for p in pairs if p["normal_path"] and p["thermal_path"]
                      and p["raw_bin"] and p["raw_size_matches"]]
    raw_combos = Counter(
        (e["f1"], e["f2"], e["f6"] is not None, e["size_matches"])
        for e in raw["entries"])
    return {
        "raw_entry_count": len(raw["entries"]),
        "raw_parse_errors": raw["errors"],
        "raw_size_mismatch_count": len(raw["size_mismatches"]),
        "raw_size_mismatches_sample": raw["size_mismatches"][:5],
        "raw_proto_f1_f2_f6present_sizematch_counts": [
            {"f1": k[0], "f2": k[1], "f6_present": k[2],
             "size_matches": k[3], "count": v}
            for k, v in sorted(raw_combos.items(), key=lambda kv: -kv[1])
        ],
        "target_file_count": len(target_files),
        "scan_pair_count": len(pairs),
        "complete_pair_count": len(complete_pairs),
        "missing_variants": [
            {"seq": p["seq"], "scan": p["scan"],
             "has_normal": bool(p["normal_path"]),
             "has_thermal": bool(p["thermal_path"])}
            for p in pairs if not (p["normal_path"] and p["thermal_path"])
        ],
        "missing_raw": [
            {"seq": p["seq"], "scan": p["scan"]}
            for p in pairs if not (p["raw_bin"] and p["raw_size_matches"])
        ],
        "unmatched_targets": unmatched,
        "pairs": pairs,
    }


def find_pair(seq: int, scan: int, target_dir: str = "target",
              raw_dir: str = "raw") -> dict | None:
    disc = discover_pairs(target_dir, raw_dir)
    for p in disc["pairs"]:
        if p["seq"] == seq and p["scan"] == scan:
            return p
    return None


def find_smallest_pair(target_dir: str = "target",
                       raw_dir: str = "raw") -> dict | None:
    disc = discover_pairs(target_dir, raw_dir)
    pairs = [p for p in disc["pairs"] if p["normal_path"] and p["thermal_path"]]
    if not pairs:
        return None
    return min(pairs, key=lambda p: os.path.getsize(p["normal_path"]))


# ---------------------------------------------------------------------------
# 2. E57 inspection / verification
# ---------------------------------------------------------------------------


def xml_summary(path: str) -> dict:
    """Parse cleaned XML and return a compact, namespace-agnostic summary."""
    hdr = read_header(path)
    xml_off, xml_cleaned_len = hdr[2], hdr[3]
    with open(path, "rb") as f:
        f.seek(xml_off)
        raw_tail = f.read()
    idx = np.arange(xml_off, xml_off + len(raw_tail), dtype=np.int64)
    cleaned_all = np.frombuffer(raw_tail, dtype=np.uint8)[(idx % 1024) < 1020]
    doc_bytes = cleaned_all[:xml_cleaned_len].tobytes()
    trailing_cleaned = int(len(cleaned_all) - xml_cleaned_len)
    root = ET.fromstring(doc_bytes)

    def find_text(local_name):
        for el in root.iter():
            if _local(el.tag) == local_name:
                return (el.text or "").strip()
        return None

    def find_el(local_name):
        for el in root.iter():
            if _local(el.tag) == local_name:
                return el
        return None

    points_el = None
    for el in root.iter():
        if _local(el.tag) == "points" and "recordCount" in el.attrib:
            points_el = el
            break
    record_count = int(points_el.attrib["recordCount"]) if points_el is not None else None
    points_file_offset = int(points_el.attrib.get("fileOffset", -1)) if points_el is not None else None
    proto_fields = []
    if points_el is not None:
        proto = None
        for ch in points_el:
            if _local(ch.tag) == "prototype":
                proto = ch
                break
        if proto is not None:
            for ch in proto:
                proto_fields.append({
                    "name": _local(ch.tag),
                    "type": ch.attrib.get("type"),
                    "precision": ch.attrib.get("precision"),
                    "minimum": ch.attrib.get("minimum"),
                    "maximum": ch.attrib.get("maximum"),
                    "text": (ch.text or "").strip(),
                })

    row_max = find_text("rowMaximum")
    col_max = find_text("columnMaximum")
    row_min = find_text("rowMinimum")
    col_min = find_text("columnMinimum")
    pose_rotation = {}
    pose_el = find_el("pose")
    if pose_el is not None:
        for ch in pose_el:
            if _local(ch.tag) == "rotation":
                for q in ch:
                    nm = _local(q.tag)
                    if nm in ("w", "x", "y", "z"):
                        try:
                            pose_rotation[nm] = float((q.text or "0").strip())
                        except ValueError:
                            pass
    bounds = {}
    cb = find_el("cartesianBounds")
    if cb is not None:
        std = {}
        for ch in cb:
            nm = _local(ch.tag)
            if nm in ("x", "y", "z"):
                bounds[nm] = [ch.attrib.get("minimum"), ch.attrib.get("maximum")]
            elif nm in ("xMinimum", "xMaximum", "yMinimum", "yMaximum",
                        "zMinimum", "zMaximum"):
                std[nm] = (ch.text or "").strip()
        for axis in ("x", "y", "z"):
            if axis not in bounds and (axis + "Minimum") in std:
                bounds[axis] = [std[axis + "Minimum"], std[axis + "Maximum"]]
    intensity_limits = {}
    il = find_el("intensityLimits")
    if il is not None:
        for ch in il:
            intensity_limits[_local(ch.tag)] = (ch.text or "").strip()
    color_limits = {}
    cl = find_el("colorLimits")
    if cl is not None:
        for ch in cl:
            color_limits[_local(ch.tag)] = (ch.text or "").strip()

    names = Counter(_local(el.tag) for el in root.iter())
    # Which optional top-level sections exist under the data3D vectorChild?
    data3d = find_el("data3D")
    child_sections = []
    if data3d is not None:
        for el in data3d.iter():
            if _local(el.tag) == "vectorChild":
                for ch in el:
                    nm = _local(ch.tag)
                    if nm not in ("cartesianBounds", "indexBounds", "intensityLimits",
                                  "colorLimits", "pose", "points", "guid", "name",
                                  "temperature", "relativeHumidity", "atmosphericPressure",
                                  "acquisitionStart", "acquisitionEnd"):
                        child_sections.append(nm)
                break

    def _int_or_none(s):
        try:
            return int(s)
        except Exception:
            return None

    return {
        "xml_doc_bytes": len(doc_bytes),
        "xml_trailing_cleaned_bytes": trailing_cleaned,
        "e57LibraryVersion": find_text("e57LibraryVersion"),
        "formatName": find_text("formatName"),
        "guid": find_text("guid"),
        "scan_name": find_text("name"),
        "recordCount": record_count,
        "points_fileOffset": points_file_offset,
        "rowMinimum": row_min,
        "rowMaximum": _int_or_none(row_max),
        "columnMinimum": col_min,
        "columnMaximum": _int_or_none(col_max),
        "rowMinimum_empty": row_min in (None, ""),
        "columnMinimum_empty": col_min in (None, ""),
        "intensityLimits": intensity_limits,
        "colorLimits": color_limits,
        "cartesianBounds": bounds,
        "pose_rotation": pose_rotation,
        "acquisitionStart": find_text("acquisitionStart"),
        "acquisitionEnd": find_text("acquisitionEnd"),
        "sensorModel": find_text("sensorModel"),
        "sensorSerialNumber": find_text("sensorSerialNumber"),
        "sensorFirmwareVersion": find_text("sensorFirmwareVersion"),
        "sensorHardwareVersion": find_text("sensorHardwareVersion"),
        "prototype_fields": proto_fields,
        "prototype_field_names": [p["name"] for p in proto_fields],
        "child_sections": child_sections,
        "has_imu": "imu" in names,
        "has_colour": "colour" in names,
        "has_thermal": "thermal" in names,
        "has_images2D": "images2D" in names,
        "element_counts": dict(sorted(names.items())),
        "total_elements": sum(names.values()),
    }


def _walk_payload_blocks(payload: np.ndarray) -> dict:
    """Walk E57 CompressedVector blocks in the cleaned payload."""
    blocks = []
    hoff = 16
    n = len(payload)
    errors = []
    while hoff + 24 <= n:
        h = struct.unpack_from("<12H", payload, hoff)
        if h[0] != 1 or h[2] != 9:
            errors.append(f"bad block header at {hoff}: {h[:3]}")
            break
        lens = list(h[3:12])
        p = hoff + 24
        total = sum(lens)
        if p + total > n:
            errors.append(f"truncated block at {hoff}: needs {total}, has {n - p}")
            break
        next_hoff = hoff + h[1] + 1
        pad = next_hoff - (p + total)
        n_points = lens[0] // 4 if lens[0] % 4 == 0 else None
        blocks.append({
            "hoff": hoff,
            "block_len_field": h[1],
            "field_lens": lens,
            "pad": pad,
            "n_points": n_points,
        })
        if next_hoff <= hoff:
            errors.append(f"non-advancing block at {hoff}")
            break
        hoff = next_hoff
    return {
        "blocks": blocks,
        "block_count": len(blocks),
        "end_offset": hoff,
        "payload_len": n,
        "trailing_bytes": n - hoff,
        "errors": errors,
        "prefix16": payload[:16].tobytes().hex() if n >= 16 else None,
    }


def expected_bitstream_lens(point_counts, width):
    """Expected per-block byte lengths for a continuous LSB bitstream field.

    Matches the observed target/e57write rule: intermediate blocks flush
    to a 16-bit boundary; the final block flushes ceil(bits/8) and pads
    to an even byte count.
    """
    out = []
    emitted = 0
    cum_points = 0
    nb = len(point_counts)
    for i, npts in enumerate(point_counts):
        cum_points += npts
        cum_bits = cum_points * width
        if i < nb - 1:
            target = (cum_bits - (cum_bits % 16)) // 8
        else:
            target = (cum_bits + 7) // 8
        nbytes = target - emitted
        if i == nb - 1 and nbytes % 2:
            nbytes += 1
        out.append(nbytes)
        emitted = target
    return out


def _bitstream_values(byte_chunks, width, count):
    bits = np.unpackbits(np.concatenate(byte_chunks), bitorder="little")
    need = count * width
    if len(bits) < need:
        raise ValueError(f"bitstream short: {len(bits)} bits < {need}")
    bits = bits[:need].reshape(count, width)
    vals = np.zeros(count, dtype=np.int64)
    for j in range(width):
        vals |= bits[:, j].astype(np.int64) << j
    return vals


def inspect_e57(path: str, decode: bool = True, roundtrip: bool = False,
                checksums: bool = False) -> dict:
    """Verify an E57 file: header, XML, payload blocks, widths, points.

    If decode=True, decodes all points and checks record count and index
    ranges.  If roundtrip=True, rebuilds the cleaned payload from the
    decoded points and compares it byte-for-byte with the file payload.
    """
    out = {"path": path, "ok": True, "errors": [], "warnings": []}
    try:
        st_size = os.path.getsize(path)
        hdr = read_header(path)
        out["header"] = {
            "magic": "ASTM-E57",
            "values": list(hdr),
            "file_size_actual": st_size,
            "file_size_field": hdr[1],
            "xml_offset": hdr[2],
            "xml_cleaned_size": hdr[3],
            "block_align": hdr[4],
            "version_flag": hdr[5],
            "last_field": hdr[6],
        }
        if hdr[1] != st_size:
            out["errors"].append(f"file_size_field {hdr[1]} != actual {st_size}")
        if hdr[4] != 1024:
            out["errors"].append(f"hdr[4]={hdr[4]} != 1024")
        if hdr[5] != 1:
            out["errors"].append(f"hdr[5]={hdr[5]} != 1")
        if not (64 <= hdr[2] <= st_size):
            out["errors"].append(f"bad xml_offset {hdr[2]}")
        if checksums:
            ck = verify_page_checksums(path)
            out["page_checksums"] = {
                k: ck[k] for k in ("pages", "ok", "size_aligned_1024",
                                   "mismatch_count", "first_mismatches")
            }
            if not ck["ok"]:
                out["errors"].append(
                    f"page CRC-32C checksum mismatch on {ck['mismatch_count']} "
                    f"of {ck['pages']} pages (strict readers such as "
                    f"CloudCompare/libE57 will reject the file)")
        xml = xml_summary(path)
        out["xml"] = xml
        if xml["recordCount"] is None:
            out["errors"].append("no recordCount in XML")
        if xml["rowMaximum"] is None or xml["columnMaximum"] is None:
            out["errors"].append("missing row/column maximum in XML")
        scans = list_scans(path)
        out["scan_count"] = len(scans)
        out["scans"] = scans
        if len(scans) > 1:
            out["multi_scan"] = True
            scan_reports = []
            for sc in scans:
                si = int(sc["index"])
                srep = dict(sc)
                if decode:
                    try:
                        pts = read_points(path, scan_index=si)
                        cnt = int(len(pts["X"]))
                        srep["decoded"] = {
                            "count": cnt,
                            "finite_xyz": bool(
                                np.isfinite(pts["X"]).all()
                                and np.isfinite(pts["Y"]).all()
                                and np.isfinite(pts["Z"]).all()),
                            "row_min": int(pts["row"].min()) if cnt else None,
                            "row_max": int(pts["row"].max()) if cnt else None,
                            "col_min": int(pts["col"].min()) if cnt else None,
                            "col_max": int(pts["col"].max()) if cnt else None,
                        }
                        if (sc.get("record_count") is not None
                                and cnt != int(sc["record_count"])):
                            out["errors"].append(
                                f"scan {si} decoded count {cnt} != "
                                f"recordCount {sc['record_count']}")
                    except Exception as exc:
                        out["errors"].append(
                            f"scan {si} decode failed: {type(exc).__name__}: {exc}")
                        srep["decode_error"] = str(exc)
                scan_reports.append(srep)
            out["scans"] = scan_reports
            out["ok"] = len(out["errors"]) == 0
            out["warnings"].append(
                f"multi-scan E57: {len(scans)} data3D scans; validated per scan")
            return out
        payload = clean_payload(path)
        out["payload_cleaned_len"] = int(len(payload))
        out["last_field_minus_payload"] = int(hdr[6] - len(payload))
        if hdr[6] != len(payload) + 16:
            out["warnings"].append(
                f"hdr[6]={hdr[6]} != cleaned_payload+16={len(payload) + 16}")
        walk = _walk_payload_blocks(payload)
        out["blocks"] = {
            "block_count": walk["block_count"],
            "end_offset": walk["end_offset"],
            "payload_len": walk["payload_len"],
            "trailing_bytes": walk["trailing_bytes"],
            "errors": walk["errors"],
            "prefix16": walk["prefix16"],
            "pads": sorted(set(b["pad"] for b in walk["blocks"])),
            "block_point_counts_distinct": sorted(set(b["n_points"] for b in walk["blocks"])),
            "block_len_field_first": walk["blocks"][0]["block_len_field"] if walk["blocks"] else None,
            "block_len_field_last": walk["blocks"][-1]["block_len_field"] if walk["blocks"] else None,
        }
        if walk["errors"]:
            out["errors"].extend(walk["errors"])
        if walk["trailing_bytes"] != 0:
            out["warnings"].append(f"payload trailing bytes {walk['trailing_bytes']}")

        blocks = walk["blocks"]
        if blocks:
            n_blocks = len(blocks)
            npts_list = [b["n_points"] for b in blocks]
            if any(x is None for x in npts_list):
                out["errors"].append("field0 length not divisible by 4")
            out["field_widths"] = {
                "row_bits": math.ceil(math.log2(xml["rowMaximum"] + 1)) if xml["rowMaximum"] is not None else None,
                "col_bits": math.ceil(math.log2(xml["columnMaximum"] + 1)) if xml["columnMaximum"] is not None else None,
            }
            # Check field layout inside every block.
            field_errors = []
            for bi, b in enumerate(blocks):
                lens = b["field_lens"]
                npts = b["n_points"]
                if npts is None:
                    continue
                if not all(lens[j] == 4 * npts for j in range(4)):
                    field_errors.append(f"block {bi}: float field lens {lens[:4]} != 4*{npts}")
                if not all(lens[j] == npts for j in range(4, 7)):
                    field_errors.append(f"block {bi}: rgb lens {lens[4:7]} != {npts}")
                if b["pad"] < 0 or b["pad"] > 3:
                    field_errors.append(f"block {bi}: unusual pad {b['pad']}")
                expected_block_len = 24 + sum(lens) + b["pad"] - 1
                if b["block_len_field"] != expected_block_len:
                    field_errors.append(
                        f"block {bi}: block_len_field {b['block_len_field']} != {expected_block_len}")
            if field_errors:
                out["errors"].extend(field_errors[:10])
                if len(field_errors) > 10:
                    out["errors"].append(f"... {len(field_errors) - 10} more field errors")
            out["blocks"]["field_layout_ok"] = not field_errors

            # Check bitstream lengths against width and block point counts.
            if all(x is not None for x in npts_list):
                exp_row = expected_bitstream_lens(npts_list, out["field_widths"]["row_bits"])
                exp_col = expected_bitstream_lens(npts_list, out["field_widths"]["col_bits"])
                row_lens = [b["field_lens"][7] for b in blocks]
                col_lens = [b["field_lens"][8] for b in blocks]
                out["bitstream_layout"] = {
                    "row_matches_expected": row_lens == exp_row,
                    "col_matches_expected": col_lens == exp_col,
                    "row_len_distinct": sorted(set(row_lens)),
                    "col_len_distinct": sorted(set(col_lens)),
                    "row_first_last": [row_lens[0], row_lens[-1]],
                    "col_first_last": [col_lens[0], col_lens[-1]],
                    "row_mismatch_blocks": sum(a != b for a, b in zip(row_lens, exp_row)),
                    "col_mismatch_blocks": sum(a != b for a, b in zip(col_lens, exp_col)),
                }
                if row_lens != exp_row:
                    out["warnings"].append("row bitstream block lengths differ from expected rule")
                if col_lens != exp_col:
                    out["warnings"].append("col bitstream block lengths differ from expected rule")
            out["blocks"]["total_block_points"] = sum(x for x in npts_list if x is not None)
            if xml["recordCount"] is not None and out["blocks"]["total_block_points"] != xml["recordCount"]:
                out["errors"].append(
                    f"block point sum {out['blocks']['total_block_points']} != recordCount {xml['recordCount']}")

        if decode:
            pts = read_points(path)
            out["decoded"] = {
                "count": int(len(pts["X"])),
                "dtypes": {k: str(v.dtype) for k, v in pts.items()},
                "row_min": int(pts["row"].min()) if len(pts["row"]) else None,
                "row_max": int(pts["row"].max()) if len(pts["row"]) else None,
                "col_min": int(pts["col"].min()) if len(pts["col"]) else None,
                "col_max": int(pts["col"].max()) if len(pts["col"]) else None,
                "finite_xyz": bool(np.isfinite(pts["X"]).all() and np.isfinite(pts["Y"]).all()
                                   and np.isfinite(pts["Z"]).all()),
                "finite_I": bool(np.isfinite(pts["I"]).all()),
            }
            if xml["recordCount"] is not None and out["decoded"]["count"] != xml["recordCount"]:
                out["errors"].append("decoded count != recordCount")
            if xml["rowMaximum"] is not None and out["decoded"]["row_max"] > xml["rowMaximum"]:
                out["errors"].append("decoded row > rowMaximum")
            if xml["columnMaximum"] is not None and out["decoded"]["col_max"] > xml["columnMaximum"]:
                out["errors"].append("decoded col > columnMaximum")
            if roundtrip:
                w_r = out["field_widths"]["row_bits"]
                w_c = out["field_widths"]["col_bits"]
                rebuilt = build_payload(
                    pts["X"], pts["Y"], pts["Z"], pts["I"],
                    pts["R"], pts["G"], pts["B"], pts["row"], pts["col"],
                    w_r, w_c,
                )
                same = rebuilt == payload.tobytes()
                out["payload_roundtrip_identical"] = bool(same)
                if not same:
                    a = np.frombuffer(rebuilt, dtype=np.uint8)
                    b = payload
                    m = min(len(a), len(b))
                    ndiff = int((a[:m] != b[:m]).sum()) + abs(len(a) - len(b))
                    out["errors"].append(f"payload roundtrip differs in {ndiff} bytes")
            del pts
        if not out["errors"]:
            out["ok"] = True
        else:
            out["ok"] = False
    except Exception as exc:
        out["ok"] = False
        out["errors"].append(f"exception: {type(exc).__name__}: {exc}")
    return out


def _flatten_xml(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        root = ET.fromstring(path_or_bytes)
    else:
        root = ET.fromstring(clean_xml(path_or_bytes))
    out = []

    def walk(el, path):
        tag = _local(el.tag)
        p = path + "/" + tag
        attrs = tuple(sorted((_local(k), v) for k, v in el.attrib.items()))
        txt = (el.text or "").strip()
        out.append((p, attrs, txt))
        for ch in el:
            walk(ch, p)

    walk(root, "")
    return out


def _xml_values_close(a: str, b: str, rtol=1e-5, atol=1e-7) -> bool:
    if a == b:
        return True
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= atol + rtol * max(abs(fa), abs(fb))
    except Exception:
        return False


def xml_semantic_diff(xml_a, xml_b, rtol=1e-5, atol=1e-7) -> dict:
    """Compare two cleaned XML documents (bytes or paths), tolerance-aware
    for numeric text/attributes."""
    fa = _flatten_xml(xml_a)
    fb = _flatten_xml(xml_b)
    diffs = []
    n = max(len(fa), len(fb))
    for i in range(n):
        if i >= len(fa):
            diffs.append({"index": i, "only_in": "b", "entry": fb[i]})
            continue
        if i >= len(fb):
            diffs.append({"index": i, "only_in": "a", "entry": fa[i]})
            continue
        pa, aa, ta = fa[i]
        pb, ab, tb = fb[i]
        if pa != pb:
            diffs.append({"index": i, "path_a": pa, "path_b": pb})
            continue
        # attributes
        if len(aa) != len(ab) or any(ka != kb for (ka, _), (kb, _) in zip(aa, ab)):
            diffs.append({"index": i, "path": pa, "attrs_a": aa, "attrs_b": ab})
            continue
        bad_attr = None
        for (ka, va), (kb, vb) in zip(aa, ab):
            if va != vb and not _xml_values_close(va, vb, rtol, atol):
                bad_attr = (ka, va, vb)
                break
        if bad_attr:
            diffs.append({"index": i, "path": pa, "attr_diff": bad_attr})
            continue
        if ta != tb and not _xml_values_close(ta, tb, rtol, atol):
            diffs.append({"index": i, "path": pa, "text_a": ta, "text_b": tb})
    return {"equal": not diffs, "diff_count": len(diffs), "diffs": diffs[:50]}


def roundtrip_e57(path: str, out_path: str | None = None) -> dict:
    """Full read -> write_e57 -> read-back round-trip test.

    Returns payload byte-identity, point exactness, XML semantic diff and
    header comparison.  Writes a temporary file if out_path is None.
    """
    pts = read_points(path)
    hdr = read_header(path)
    xml_src = clean_xml(path)
    tmp = None
    if out_path is None:
        fd, tmp = tempfile.mkstemp(suffix=".e57", prefix="blk360tool_rt_")
        os.close(fd)
        out_path = tmp
    try:
        info = write_e57(out_path, pts, xml_src)
        hdr2 = read_header(out_path)
        pts2 = read_points(out_path)
        points_exact = all(np.array_equal(pts[k], pts2[k]) for k in REQUIRED_KEYS)
        payload_src = clean_payload(path)
        payload_dst = clean_payload(out_path)
        payload_same = payload_src.tobytes() == payload_dst.tobytes()
        xml_diff = xml_semantic_diff(xml_src, clean_xml(out_path))
        res = {
            "source": path,
            "written": out_path if tmp is None else "<temp>",
            "source_header": list(hdr),
            "written_header": list(hdr2),
            "written_info": info,
            "payload_identical": bool(payload_same),
            "points_exact": bool(points_exact),
            "xml_semantic_equal": xml_diff["equal"],
            "xml_diff_count": xml_diff["diff_count"],
            "xml_diffs_first": xml_diff["diffs"][:10],
            "source_payload_len": int(len(payload_src)),
            "written_payload_len": int(len(payload_dst)),
            "file_size_source": os.path.getsize(path),
            "file_size_written": os.path.getsize(out_path),
        }
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    return res


# ---------------------------------------------------------------------------
# 3. Decode hook (oracle / target replay / synthetic / raw decoder)
# ---------------------------------------------------------------------------


def load_oracle(path: str = "oracle.npz") -> dict:
    d = np.load(path)
    pts = {k: d[k] for k in REQUIRED_KEYS if k in d.files}
    return normalize_points(pts)


def synthetic_points(n: int = 10000, seed: int = 42,
                     anomalies: bool = False,
                     row_max: int = 2755, col_max: int = 5399) -> dict:
    """Generate synthetic points on the BLK360 grid.

    If anomalies=True, injects a few far reflections, zero-intensity
    points, duplicate (row,col) cells and an isolated 3D outlier so the
    filters can be exercised deterministically.
    """
    rng = np.random.default_rng(seed)
    n_base = n
    row = rng.integers(0, row_max + 1, size=n_base, dtype=np.int64)
    col = rng.integers(0, col_max + 1, size=n_base, dtype=np.int64)
    rng_m = rng.uniform(0.05, 20.0, size=n_base).astype(np.float64)
    az = rng.uniform(-math.pi, math.pi, size=n_base)
    el = rng.uniform(-1.1, 1.5, size=n_base)
    X = (rng_m * np.cos(el) * np.cos(az)).astype("<f4")
    Y = (rng_m * np.cos(el) * np.sin(az)).astype("<f4")
    Z = (rng_m * np.sin(el)).astype("<f4")
    I = rng.uniform(0.0, 1.0, size=n_base).astype("<f4")
    R = rng.integers(0, 256, size=n_base, dtype=np.uint8)
    G = rng.integers(0, 256, size=n_base, dtype=np.uint8)
    B = rng.integers(0, 256, size=n_base, dtype=np.uint8)
    parts = [X, Y, Z, I, R, G, B, row, col]
    if anomalies:
        # far reflections: 5 points at 30-80 m
        nf = 5
        fr = rng.uniform(30, 80, size=nf).astype("<f4")
        faz = rng.uniform(-math.pi, math.pi, size=nf)
        fel = rng.uniform(-1.0, 1.0, size=nf)
        fX = fr * np.cos(fel) * np.cos(faz)
        fY = fr * np.cos(fel) * np.sin(faz)
        fZ = fr * np.sin(fel)
        fI = rng.uniform(0.01, 0.2, size=nf).astype("<f4")
        fR = rng.integers(0, 256, size=nf, dtype=np.uint8)
        fG = rng.integers(0, 256, size=nf, dtype=np.uint8)
        fB = rng.integers(0, 256, size=nf, dtype=np.uint8)
        frow = rng.integers(0, row_max + 1, size=nf, dtype=np.int64)
        fcol = rng.integers(0, col_max + 1, size=nf, dtype=np.int64)
        # zero intensity: 7 points
        nz = 7
        zI = np.zeros(nz, dtype="<f4")
        zX = rng.uniform(-5, 5, size=nz).astype("<f4")
        zY = rng.uniform(-5, 5, size=nz).astype("<f4")
        zZ = rng.uniform(-5, 5, size=nz).astype("<f4")
        zR = rng.integers(0, 256, size=nz, dtype=np.uint8)
        zG = rng.integers(0, 256, size=nz, dtype=np.uint8)
        zB = rng.integers(0, 256, size=nz, dtype=np.uint8)
        zrow = rng.integers(0, row_max + 1, size=nz, dtype=np.int64)
        zcol = rng.integers(0, col_max + 1, size=nz, dtype=np.int64)
        # duplicate cells: copy 6 existing points
        nd = 6
        di = rng.integers(0, n_base, size=nd)
        dX, dY, dZ = X[di], Y[di], Z[di]
        dI, dR, dG, dB = I[di], R[di], G[di], B[di]
        drow, dcol = row[di], col[di]
        # isolated 3D outlier: 1 point near origin-ish, away from cloud
        iso_X = np.array([0.0], dtype="<f4")
        iso_Y = np.array([0.0], dtype="<f4")
        iso_Z = np.array([0.0], dtype="<f4")
        iso_I = np.array([0.5], dtype="<f4")
        iso_R = np.array([128], dtype=np.uint8)
        iso_G = np.array([128], dtype=np.uint8)
        iso_B = np.array([128], dtype=np.uint8)
        iso_row = np.array([0], dtype=np.int64)
        iso_col = np.array([0], dtype=np.int64)
        parts = [np.concatenate([p, q]) for p, q in zip(
            parts,
            [np.concatenate([fX, zX, dX, iso_X]),
             np.concatenate([fY, zY, dY, iso_Y]),
             np.concatenate([fZ, zZ, dZ, iso_Z]),
             np.concatenate([fI, zI, dI, iso_I]),
             np.concatenate([fR, zR, dR, iso_R]),
             np.concatenate([fG, zG, dG, iso_G]),
             np.concatenate([fB, zB, dB, iso_B]),
             np.concatenate([frow, zrow, drow, iso_row]),
             np.concatenate([fcol, zcol, dcol, iso_col])],
        )]
    X, Y, Z, I, R, G, B, row, col = parts
    return normalize_points({
        "X": X, "Y": Y, "Z": Z, "I": I, "R": R, "G": G, "B": B,
        "row": row, "col": col,
    })


def decode_from_raw(bin_path: str, *, range_a=None, range_b=None,
                    beta_c0=None, drop_isolated=False, geometry=None,
                    range_smoothing=False, signal_ranges=None) -> dict:
    """Decode a raw BLK360 ``dataentry_*.bin`` file with :mod:`blk360tool.raw`.

    ``range_b`` and ``beta_c0`` default to the scan's own calibration and
    ``geometry`` to ``"mirror_model"`` (``"single_offset"`` if ``beta_c0`` is
    given), see :mod:`blk360tool.scanner_calibration`; its warnings are issued
    with :func:`warnings.warn`.  ``range_smoothing`` and ``signal_ranges`` are
    those of :func:`blk360tool.pipeline.convert_raw_capture`.
    """
    import warnings as _warnings
    from .scanner_calibration import default_calibration, find_sequence_proto
    from .raw import (type9_payloads, encoder_entries, decode_payloads,
                      scan_grid)
    import os as _os
    pays = type9_payloads(bin_path)
    enc = encoder_entries(bin_path)
    grid = scan_grid(_os.path.splitext(bin_path)[0] + ".proto")
    cal, notes = default_calibration(
        bin_path, pays, enc, grid,
        calibration={"range_a": range_a, "range_b": range_b,
                     "beta_c0": beta_c0}, geometry=geometry,
        sequence_proto=find_sequence_proto(bin_path))
    shift = None
    if range_smoothing or signal_ranges:
        from .range_smoothing import range_shifts
        shift, done = range_shifts(pays, enc, cal, signal=signal_ranges,
                                   smoothing=range_smoothing)
        notes = notes + done["warnings"]
    for note in notes:
        _warnings.warn(f"{_os.path.basename(_os.fspath(bin_path))}: {note}",
                       stacklevel=2)
    pts = decode_payloads(pays, enc, range_a=cal["range_a"],
                          range_b=cal["range_b"], beta_c0=cal["beta_c0"],
                          mirror_model=cal.get("mirror_model"),
                          range_shift=shift,
                          drop_isolated=drop_isolated,
                          r_grid=grid["rows"], c_grid=grid["cols"],
                          step=grid["step"])
    return normalize_points(pts)


def parse_decode_source(spec: str) -> dict:
    """Parse a decode source spec.

    Accepted forms:
      oracle[:PATH]             -> npz with X,Y,Z,I,R,G,B,row,col
      npz:PATH                  -> same, explicit
      target[:PATH]             -> replay points from an E57 (target)
      raw[:PATH]                -> call t9decode hook on a .bin
      synthetic[:n=10000,seed=42,anomalies=1]
    """
    if spec is None:
        spec = "oracle"
    kind, _, arg = spec.partition(":")
    kind = kind.strip().lower()
    if kind == "oracle":
        return {"kind": "npz", "path": arg or "oracle.npz", "label": spec}
    if kind == "npz":
        return {"kind": "npz", "path": arg, "label": spec}
    if kind == "target":
        return {"kind": "target", "path": arg or None, "label": spec}
    if kind == "raw":
        return {"kind": "raw", "path": arg or None, "label": spec}
    if kind == "synthetic":
        params = {"n": 10000, "seed": 42, "anomalies": 0}
        for part in arg.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
                params[k.strip()] = int(v)
            else:
                params["n"] = int(part)
        return {"kind": "synthetic", "params": params, "label": spec}
    raise ValueError(f"unknown decode source kind: {kind!r} (spec={spec!r})")


def decode_points(source_spec: str, pair: dict | None = None,
                  target_path: str | None = None,
                  allow_fallback: bool = False) -> dict:
    """Resolve a decode source to a normalized point dict."""
    src = parse_decode_source(source_spec)
    kind = src["kind"]
    if kind == "npz":
        return load_oracle(src["path"])
    if kind == "synthetic":
        p = src["params"]
        return synthetic_points(n=int(p.get("n", 10000)),
                                seed=int(p.get("seed", 42)),
                                anomalies=bool(int(p.get("anomalies", 0))))
    if kind == "target":
        path = src["path"] or target_path or (pair or {}).get("normal_path")
        if not path:
            raise ValueError("target decode source needs a path or a pair/target_path")
        return normalize_points(read_points(path))
    if kind == "raw":
        path = src["path"] or (pair or {}).get("raw_bin")
        if not path:
            raise ValueError("raw decode source needs a .bin path or a discovered pair")
        try:
            return decode_from_raw(path)
        except NotImplementedError:
            if not allow_fallback:
                raise
            return synthetic_points(n=10000, seed=42)
    raise ValueError(f"unsupported decode source kind {kind}")


# ---------------------------------------------------------------------------
# 5. Comparison (produced vs target)
# ---------------------------------------------------------------------------


def _grid_coverage(points: dict, row_max: int, col_max: int) -> dict:
    n = len(points["X"])
    row, col = points["row"], points["col"]
    base = int(col_max) + 1
    if n:
        key = _grid_key(row, col, base)
        uk = np.unique(key)
        occ = int(len(uk))
        rows = int(len(np.unique(row)))
        cols = int(len(np.unique(col)))
    else:
        uk = np.zeros(0, dtype=np.int64)
        occ = rows = cols = 0
    total = int(row_max + 1) * int(col_max + 1)
    return {
        "count": int(n),
        "occupied_cells": occ,
        "total_cells": total,
        "occupancy": float(occ / total) if total else None,
        "rows_occupied": rows,
        "cols_occupied": cols,
        "rows_total": int(row_max + 1),
        "cols_total": int(col_max + 1),
        "_unique_keys": uk,
    }


def compare_points(produced: dict, target: dict,
                   tol_xyz: float = 1e-4, tol_intensity: float = 1e-5,
                   row_max: int | None = None,
                   col_max: int | None = None) -> dict:
    """Compare produced vs target point clouds.

    Reports direct order-wise error stats when counts match, plus
    key-based ((row,col)) matching and grid coverage so filtered or
    reordered outputs can also be checked.
    """
    p = normalize_points(produced)
    t = normalize_points(target)
    n_p, n_t = len(p["X"]), len(t["X"])
    if row_max is None:
        row_max = int(max(t["row"].max() if n_t else 0, p["row"].max() if n_p else 0))
    if col_max is None:
        col_max = int(max(t["col"].max() if n_t else 0, p["col"].max() if n_p else 0))
    base = int(col_max) + 1
    res = {
        "produced_count": int(n_p),
        "target_count": int(n_t),
        "count_equal": n_p == n_t,
        "tolerances": {"xyz": tol_xyz, "intensity": tol_intensity},
        "grid_bounds": {"row_max": int(row_max), "col_max": int(col_max)},
    }

    # Direct order-wise comparison if same length
    if n_p == n_t and n_p > 0:
        dx = np.abs(p["X"].astype(np.float64) - t["X"].astype(np.float64))
        dy = np.abs(p["Y"].astype(np.float64) - t["Y"].astype(np.float64))
        dz = np.abs(p["Z"].astype(np.float64) - t["Z"].astype(np.float64))
        di = np.abs(p["I"].astype(np.float64) - t["I"].astype(np.float64))
        dxyz = np.maximum(np.maximum(dx, dy), dz)
        rgb_mismatch = (
            (p["R"] != t["R"]).astype(np.int64)
            + (p["G"] != t["G"]).astype(np.int64)
            + (p["B"] != t["B"]).astype(np.int64)
        )
        row_mismatch = int((p["row"] != t["row"]).sum())
        col_mismatch = int((p["col"] != t["col"]).sum())
        res["direct_order"] = {
            "xyz_max_abs": float(dxyz.max()),
            "xyz_mean_abs": float(dxyz.mean()),
            "xyz_rmse": float(np.sqrt(np.mean(dxyz ** 2))),
            "xyz_quantiles": {
                "p50": float(np.quantile(dxyz, 0.5)),
                "p99": float(np.quantile(dxyz, 0.99)),
                "p100": float(dxyz.max()),
            },
            "x_max_abs": float(dx.max()), "y_max_abs": float(dy.max()),
            "z_max_abs": float(dz.max()),
            "intensity_max_abs": float(di.max()),
            "intensity_mean_abs": float(di.mean()),
            "rgb_channel_mismatches": int(rgb_mismatch.sum()),
            "rgb_exact_points": int((rgb_mismatch == 0).sum()),
            "row_mismatches": row_mismatch,
            "col_mismatches": col_mismatch,
            "rowcol_exact": bool(row_mismatch == 0 and col_mismatch == 0),
        }
    elif n_p == 0 or n_t == 0:
        res["direct_order"] = None
    else:
        res["direct_order"] = {
            "skipped": True,
            "reason": f"counts differ ({n_p} vs {n_t})",
        }

    # Key-based matching (row,col).  Duplicate cells are matched by first
    # occurrence on both sides; direct_order is authoritative for duplicate
    # ordering when counts match.
    kp = _grid_key(p["row"], p["col"], base) if n_p else np.zeros(0, dtype=np.int64)
    kt = _grid_key(t["row"], t["col"], base) if n_t else np.zeros(0, dtype=np.int64)
    if n_t:
        ut, it = np.unique(kt, return_index=True)
        if n_p:
            up, ip = np.unique(kp, return_index=True)
            pos = np.searchsorted(ut, kp)
            valid = pos < len(ut)
            posc = np.where(valid, pos, 0)
            match = valid & (ut[posc] == kp)
            matched = int(match.sum())
            # unique-key match with first occurrence on each side
            posu = np.searchsorted(ut, up)
            validu = posu < len(ut)
            posuc = np.where(validu, posu, 0)
            umatch = validu & (ut[posuc] == up)
            common_keys = int(umatch.sum())
            if common_keys:
                pidx = ip[umatch]
                tix = it[posuc[umatch]]
                dx = np.abs(p["X"][pidx].astype(np.float64) - t["X"][tix].astype(np.float64))
                dy = np.abs(p["Y"][pidx].astype(np.float64) - t["Y"][tix].astype(np.float64))
                dz = np.abs(p["Z"][pidx].astype(np.float64) - t["Z"][tix].astype(np.float64))
                di = np.abs(p["I"][pidx].astype(np.float64) - t["I"][tix].astype(np.float64))
                dxyz = np.maximum(np.maximum(dx, dy), dz)
                rgb_mismatch = (
                    (p["R"][pidx] != t["R"][tix]).astype(np.int64)
                    + (p["G"][pidx] != t["G"][tix]).astype(np.int64)
                    + (p["B"][pidx] != t["B"][tix]).astype(np.int64)
                )
                key_err = {
                    "matched_unique_keys": common_keys,
                    "xyz_max_abs": float(dxyz.max()),
                    "xyz_mean_abs": float(dxyz.mean()),
                    "intensity_max_abs": float(di.max()),
                    "rgb_channel_mismatches": int(rgb_mismatch.sum()),
                    "rgb_exact_points": int((rgb_mismatch == 0).sum()),
                }
            else:
                key_err = {"matched_unique_keys": 0}
            res["key_match"] = {
                "matched_points": matched,
                "produced_only_points": int(n_p - matched),
                "target_only_points": int(n_t - matched),
                "produced_unique_keys": int(len(up)),
                "target_unique_keys": int(len(ut)),
                "common_unique_keys": common_keys,
                "produced_key_coverage": float(common_keys / len(up)),
                "target_key_coverage": float(common_keys / len(ut)),
                **key_err,
            }
        else:
            res["key_match"] = {"matched_points": 0, "produced_only_points": 0,
                                "target_only_points": int(n_t),
                                "produced_unique_keys": 0,
                                "target_unique_keys": int(len(ut)),
                                "common_unique_keys": 0}
    else:
        res["key_match"] = {"matched_points": 0, "produced_only_points": int(n_p),
                            "target_only_points": 0}

    # Grid coverage
    gp = _grid_coverage(p, row_max, col_max)
    gt = _grid_coverage(t, row_max, col_max)
    ukp, ukt = gp.pop("_unique_keys"), gt.pop("_unique_keys")
    if len(ukt) and len(ukp):
        pos = np.searchsorted(ukt, ukp)
        valid = pos < len(ukt)
        posc = np.where(valid, pos, 0)
        common = int((valid & (ukt[posc] == ukp)).sum())
    else:
        common = 0
    res["grid_coverage"] = {
        "produced": gp,
        "target": gt,
        "common_cells": common,
        "produced_only_cells": int(gp["occupied_cells"] - common),
        "target_only_cells": int(gt["occupied_cells"] - common),
        "cell_jaccard": float(common / (gp["occupied_cells"] + gt["occupied_cells"] - common))
        if (gp["occupied_cells"] + gt["occupied_cells"] - common) else None,
    }

    # Pass flags
    do = res.get("direct_order") or {}
    km = res.get("key_match") or {}
    res["pass"] = {
        "counts_equal": bool(n_p == n_t),
        "direct_xyz_within_tol": bool(do.get("xyz_max_abs", 0.0) <= tol_xyz) if n_p == n_t and n_p else n_p == n_t,
        "direct_intensity_within_tol": bool(do.get("intensity_max_abs", 0.0) <= tol_intensity) if n_p == n_t and n_p else n_p == n_t,
        "direct_rgb_exact": bool(do.get("rgb_channel_mismatches", 0) == 0) if n_p == n_t else False,
        "direct_rowcol_exact": bool(do.get("rowcol_exact", False)) if n_p == n_t and n_p else n_p == n_t,
        "key_match_xyz_within_tol": bool(km.get("xyz_max_abs", 0.0) <= tol_xyz) if km.get("matched_points", 0) else None,
        "key_match_intensity_within_tol": bool(km.get("intensity_max_abs", 0.0) <= tol_intensity) if km.get("matched_points", 0) else None,
    }
    res["pass"]["exact_replay"] = bool(
        res["pass"]["counts_equal"]
        and res["pass"]["direct_xyz_within_tol"]
        and res["pass"]["direct_intensity_within_tol"]
        and res["pass"]["direct_rgb_exact"]
        and res["pass"]["direct_rowcol_exact"]
    )
    return res


def compare_e57(produced_path: str, target_path: str,
                tol_xyz: float = 1e-4,
                tol_intensity: float = 1e-5,
                target_points: dict | None = None) -> dict:
    """Read both E57s and compare them (optionally reuse target points)."""
    p = read_points(produced_path)
    t = target_points if target_points is not None else read_points(target_path)
    row_max = col_max = None
    try:
        xs = xml_summary(target_path)
        row_max = xs.get("rowMaximum")
        col_max = xs.get("columnMaximum")
    except Exception:
        pass
    if row_max is not None and len(p["row"]):
        row_max = max(row_max, int(p["row"].max()))
    if col_max is not None and len(p["col"]):
        col_max = max(col_max, int(p["col"].max()))
    res = compare_points(p, t, tol_xyz=tol_xyz, tol_intensity=tol_intensity,
                         row_max=row_max, col_max=col_max)
    res["produced_path"] = produced_path
    res["target_path"] = target_path
    return res


# ---------------------------------------------------------------------------
# 6. Writing wrapper
# ---------------------------------------------------------------------------


def iter_e57_points(path: str, *, blocks_per_chunk: int = 16, scan_index: int = 0):
    """Yield point chunks from an E57 without materialising the full cloud."""
    return iter_read_points(path, blocks_per_chunk=blocks_per_chunk,
                            scan_index=scan_index)


def write_points_e57_stream(out_path: str, chunks, *, xml_template_path=None,
                            xml_template_bytes=None, scan_name=None,
                            description=None, record_count=None) -> dict:
    """Stream point chunks to E57 (same template/name rules as write_points_e57)."""
    from .e57write import default_xml_template, write_e57_stream
    if xml_template_bytes is None:
        if xml_template_path is None:
            xml_template_bytes = default_xml_template()
            if scan_name is None:
                stem = os.path.splitext(os.path.basename(str(out_path)))[0]
                scan_name = stem or "scan"
        else:
            xml_template_bytes = clean_xml(xml_template_path)
    return write_e57_stream(out_path, chunks, xml_template_bytes,
                            record_count=record_count,
                            scan_name=scan_name, description=description)


def write_points_e57_scans(out_path: str, point_sets, *,
                           xml_template_path: str | None = None,
                           xml_template_bytes: bytes | None = None,
                           scan_names=None, descriptions=None) -> dict:
    """Write multiple point sets as separate data3D scans in one E57.

    Each point set uses the canonical point dict schema accepted by
    :func:`write_points_e57`.  A built-in minimal XML template is duplicated
    once per scan when no template is supplied.
    """
    point_sets = [normalize_points(p) for p in point_sets]
    if xml_template_bytes is None:
        if xml_template_path is None:
            from .e57write import default_xml_template
            xml_template_bytes = default_xml_template()
            if scan_names is None:
                stem = os.path.splitext(os.path.basename(str(out_path)))[0]
                scan_names = [f"{stem or 'scan'}_{i}" for i in range(len(point_sets))]
        else:
            xml_template_bytes = clean_xml(xml_template_path)
    return write_e57_scans(out_path, point_sets, xml_template_bytes,
                           scan_names=scan_names, descriptions=descriptions)


def read_e57_scans(path: str, *, scan_index=None, blocks_per_chunk: int = 16):
    """Read all scans (or one ``scan_index``) from a (multi-scan) E57.

    Returns a list of point dicts, or a single dict when ``scan_index`` is
    given.
    """
    scans = list_scans(path)
    if scan_index is not None:
        return read_points(path, scan_index=int(scan_index))
    if not scans:
        return [read_points(path)]
    return [read_points(path, scan_index=i) for i in range(len(scans))]


def write_points_e57(out_path: str, points: dict,
                     xml_template_path: str | None = None,
                     xml_template_bytes: bytes | None = None, *,
                     scan_name: str | None = None,
                     description: str | None = None) -> dict:
    """Write normalized points to an E57 file.

    If neither ``xml_template_path`` nor ``xml_template_bytes`` is given, a
    built-in minimal E57 XML document is used (see
    :func:`blk360tool.e57write.default_xml_template`).  ``scan_name`` sets the
    E57 scan ``<name>`` (default: output filename stem for the built-in
    template); ``description`` optionally sets the scan description.
    """
    pts = normalize_points(points)
    if xml_template_bytes is None:
        if xml_template_path is None:
            from .e57write import default_xml_template
            xml_template_bytes = default_xml_template()
            if scan_name is None:
                stem = os.path.splitext(os.path.basename(str(out_path)))[0]
                scan_name = stem or "scan"
        else:
            xml_template_bytes = clean_xml(xml_template_path)
    return write_e57(out_path, pts, xml_template_bytes,
                     scan_name=scan_name, description=description)
