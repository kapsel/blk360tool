"""CLI command implementations for blk360tool.

Split out of :mod:`blk360tool.cli`; imported and re-exported by the CLI
module, which retains argument parsing and ``main()``.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import colour as acl
from . import core as L
from . import pipeline as PL
from ._version import __version__

__all__ = ['_print_json', '_emit', '_human_summary', 'add_filter_args', 'filter_config_from_args', '_explicit_filter_overrides', '_filter_is_active', 'cmd_discover', 'cmd_inspect', '_select_roundtrip_files', 'verify_all_impl', 'cmd_verify_all', 'cmd_stats', 'cmd_filter', '_resolve_pair_and_targets', 'export_impl', 'cmd_export', 'cmd_compare', 'cmd_roundtrip', '_select_pairs', 'cmd_batch', '_emit_report', '_parse_seq_scan', '_target_for', '_seq_proto', 'cmd_colour', 'cmd_convert', '_find_scan_bin', 'cmd_calibrate', '_write_panorama_file', '_panorama_one', 'cmd_panorama', 'cmd_thermal', 'cmd_align', 'cmd_merge', 'cmd_ply']


def _print_json(obj):
    print(L.to_json(obj))


def _emit(obj, as_json: bool, out_path: str | None = None):
    if out_path:
        L.save_json(out_path, obj)
    if as_json:
        _print_json(obj)
    else:
        print(_human_summary(obj))


def _human_summary(obj):
    return json.dumps(obj, indent=2, default=L._json_default)


# ---------------------------------------------------------------------------
# Filter argument helpers
# ---------------------------------------------------------------------------


def add_filter_args(ap):
    g = ap.add_argument_group("filter options")
    g.add_argument("--range-min", type=float, default=None, help="keep range >= this (m)")
    g.add_argument("--range-max", type=float, default=None, help="keep range <= this (m)")
    g.add_argument("--intensity-min", type=float, default=None, help="keep intensity >= this")
    g.add_argument("--intensity-max", type=float, default=None, help="keep intensity <= this")
    g.add_argument("--drop-zero-intensity", action="store_true",
                   help="drop points with intensity == 0")
    g.add_argument("--far-cluster-gap", type=float, default=None,
                   help="reject range clusters separated from the main cluster by > gap (m)")
    g.add_argument("--far-cluster-min-points", type=int, default=1)
    g.add_argument("--range-mad-k", type=float, default=None,
                   help="robust range outlier rejection: keep |r-median| <= k*1.4826*MAD")
    g.add_argument("--voxel-radius", type=float, default=None,
                   help="voxel radius outlier removal radius (m)")
    g.add_argument("--voxel-min-neighbors", type=int, default=2)
    g.add_argument("--duplicate-policy", choices=["none", "first", "last", "mean", "drop_all"],
                   default="none")
    g.add_argument("--row-bounds", nargs=2, type=int, default=None, metavar=("MIN", "MAX"))
    g.add_argument("--col-bounds", nargs=2, type=int, default=None, metavar=("MIN", "MAX"))
    g.add_argument("--no-require-finite", action="store_true")


def filter_config_from_args(args):
    cfg = L.default_filter_config()
    cfg.update({
        "range_min": args.range_min,
        "range_max": args.range_max,
        "intensity_min": args.intensity_min,
        "intensity_max": args.intensity_max,
        "drop_zero_intensity": bool(args.drop_zero_intensity),
        "far_cluster_gap": args.far_cluster_gap,
        "far_cluster_min_points": args.far_cluster_min_points,
        "range_mad_k": args.range_mad_k,
        "voxel_radius": args.voxel_radius,
        "voxel_min_neighbors": args.voxel_min_neighbors,
        "duplicate_policy": args.duplicate_policy,
        "row_bounds": tuple(args.row_bounds) if args.row_bounds else None,
        "col_bounds": tuple(args.col_bounds) if args.col_bounds else None,
        "require_finite": not args.no_require_finite,
    })
    return cfg


def _explicit_filter_overrides(args):
    """Return only filter arguments explicitly different from parser defaults."""
    defaults = {
        "range_min": None, "range_max": None,
        "intensity_min": None, "intensity_max": None,
        "drop_zero_intensity": False, "far_cluster_gap": None,
        "far_cluster_min_points": 1, "range_mad_k": None,
        "voxel_radius": None, "voxel_min_neighbors": 2,
        "duplicate_policy": "none", "row_bounds": None,
        "col_bounds": None,
    }
    out = {}
    for k, default in defaults.items():
        if not hasattr(args, k):
            continue
        val = getattr(args, k)
        if isinstance(val, list) and k in ("row_bounds", "col_bounds"):
            val = tuple(val)
        if val != default:
            out[k] = val
    if getattr(args, "no_require_finite", False):
        out["require_finite"] = False
    return out


def _filter_is_active(cfg):
    keys = ["range_min", "range_max", "intensity_min", "intensity_max",
            "drop_zero_intensity", "far_cluster_gap", "range_mad_k",
            "voxel_radius", "row_bounds", "col_bounds"]
    return any(cfg.get(k) not in (None, False) for k in keys) or \
        cfg.get("duplicate_policy", "none") not in (None, "none")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_discover(args):
    disc = L.discover_pairs(args.target_dir, args.raw_dir)
    summary = {k: v for k, v in disc.items() if k != "pairs"}
    if args.json:
        _emit(disc, True, args.out)
    else:
        if args.out:
            L.save_json(args.out, disc)
        print(f"raw entries: {summary['raw_entry_count']} "
              f"(parse errors: {len(summary['raw_parse_errors'])}, "
              f"size mismatches: {summary['raw_size_mismatch_count']})")
        print("raw proto (f1,f2,f6_present,size_matches): "
              f"{summary['raw_proto_f1_f2_f6present_sizematch_counts']}")
        print(f"target files: {summary['target_file_count']}, "
              f"scan pairs: {summary['scan_pair_count']}, "
              f"complete pairs (normal+thermal+raw size match): "
              f"{summary['complete_pair_count']}")
        print(f"missing variants: {summary['missing_variants']}")
        print(f"missing raw: {summary['missing_raw']}")
        print(f"unmatched targets: {summary['unmatched_targets']}")
        print("\nseq  scan  normal_size   thermal_size  raw_bin                 raw_f1/f2  size_ok")
        for p in disc["pairs"]:
            ns = os.path.getsize(p["normal_path"]) if p["normal_path"] else 0
            ts = os.path.getsize(p["thermal_path"]) if p["thermal_path"] else 0
            meta = p.get("raw_meta") or {}
            print(f"{p['seq']:>3}  {p['scan']:>4}  {ns:>11}  {ts:>12}  "
                  f"{os.path.basename(p['raw_bin'] or '-'):<22}  "
                  f"{meta.get('f1')}/{meta.get('f2')}       {p['raw_size_matches']}")
    return 0 if summary["complete_pair_count"] == 33 else 1


def cmd_inspect(args):
    res = L.inspect_e57(args.path, decode=not args.no_decode,
                        roundtrip=args.roundtrip,
                        checksums=getattr(args, "checksums", False))
    if args.full_roundtrip:
        res["full_roundtrip"] = L.roundtrip_e57(args.path)
    if args.json:
        _emit(res, True, args.out)
    else:
        if args.out:
            L.save_json(args.out, res)
        print(f"{args.path}: ok={res['ok']} errors={res['errors']} warnings={res['warnings']}")
        print(f"  header: {res.get('header')}")
        if "blocks" in res:
            b = res["blocks"]
            print(f"  blocks: count={b['block_count']} points={b.get('total_block_points')} "
                  f"pads={b['pads']} point_counts={b['block_point_counts_distinct']} "
                  f"layout_ok={b.get('field_layout_ok')} trailing={b['trailing_bytes']}")
        if "field_widths" in res:
            print(f"  widths: {res['field_widths']} bitstream={res.get('bitstream_layout')}")
        if "xml" in res:
            x = res["xml"]
            print(f"  xml: recordCount={x['recordCount']} rowMax={x['rowMaximum']} "
                  f"colMax={x['columnMaximum']} lib={x['e57LibraryVersion']} "
                  f"sections={x['child_sections']}")
        if "payload_roundtrip_identical" in res:
            print(f"  payload_roundtrip_identical: {res['payload_roundtrip_identical']}")
        if "page_checksums" in res:
            ck = res["page_checksums"]
            print(f"  page_checksums: ok={ck['ok']} pages={ck['pages']} "
                  f"mismatches={ck['mismatch_count']}")
        if "full_roundtrip" in res:
            fr = res["full_roundtrip"]
            print(f"  full_roundtrip: payload_identical={fr['payload_identical']} "
                  f"points_exact={fr['points_exact']} "
                  f"xml_semantic_equal={fr['xml_semantic_equal']} "
                  f"xml_diff_count={fr['xml_diff_count']}")
    return 0 if res["ok"] else 1


def _select_roundtrip_files(files, n):
    if n <= 0 or not files:
        return set()
    if n >= len(files):
        return set(files)
    idx = sorted(set(int(round(i * (len(files) - 1) / (n - 1))) for i in range(n))) \
        if n > 1 else [0]
    return {files[i] for i in idx}


def verify_all_impl(target_dir="target", raw_dir="raw", decode=True,
                    roundtrip_n=0, roundtrip_files=None,
                    full_roundtrip_n=0, variant="both", json_out=None,
                    progress=True):
    import glob
    files = sorted(p for p in glob.glob(os.path.join(target_dir, "*.e57"))
                   if L.TARGET_RE.match(os.path.basename(p)))
    if variant == "normal":
        files = [p for p in files if not p.endswith("_thermal.e57")]
    elif variant == "thermal":
        files = [p for p in files if p.endswith("_thermal.e57")]
    rt_set = set()
    if roundtrip_files:
        for f in roundtrip_files:
            rt_set.add(f if os.path.exists(f) else os.path.join(target_dir, f))
    elif roundtrip_n:
        rt_set = _select_roundtrip_files(files, roundtrip_n)
    if full_roundtrip_n:
        full_set = _select_roundtrip_files(files, full_roundtrip_n)
    else:
        full_set = set()

    results = []
    t0 = time.time()
    for i, path in enumerate(files):
        t1 = time.time()
        res = L.inspect_e57(path, decode=decode, roundtrip=path in rt_set)
        if path in full_set:
            res["full_roundtrip"] = L.roundtrip_e57(path)
        res["elapsed_s"] = round(time.time() - t1, 2)
        results.append(res)
        if progress:
            print(f"[{i + 1}/{len(files)}] {os.path.basename(path)} "
                  f"ok={res['ok']} errs={len(res['errors'])} "
                  f"rt={res.get('payload_roundtrip_identical', '-')} "
                  f"{res['elapsed_s']}s", flush=True)
        del res
        gc.collect()

    # Aggregate quirks
    ok_count = sum(r["ok"] for r in results)
    widths = sorted(set((r.get("field_widths") or {}).get("row_bits") for r in results
                        if r.get("field_widths"))) 
    col_widths = sorted(set((r.get("field_widths") or {}).get("col_bits") for r in results
                            if r.get("field_widths")))
    # flatten distinct point counts per block
    pc_set = sorted(set(x for r in results
                        for x in (r.get("blocks") or {}).get("block_point_counts_distinct", [])))
    pad_set = sorted(set(x for r in results
                         for x in (r.get("blocks") or {}).get("pads", [])))
    prefixes = sorted(set((r.get("blocks") or {}).get("prefix16") for r in results
                          if r.get("blocks")))
    record_counts = sorted(set((r.get("xml") or {}).get("recordCount") for r in results))
    row_maxes = sorted(set((r.get("xml") or {}).get("rowMaximum") for r in results))
    col_maxes = sorted(set((r.get("xml") or {}).get("columnMaximum") for r in results))
    proto_fields = sorted(set(tuple((r.get("xml") or {}).get("prototype_field_names", []))
                              for r in results))
    sections = {}
    for r in results:
        key = "thermal" if r["path"].endswith("_thermal.e57") else "normal"
        sections.setdefault(key, set()).add(
            tuple((r.get("xml") or {}).get("child_sections", [])))
    xml_sizes = {}
    for r in results:
        key = "thermal" if r["path"].endswith("_thermal.e57") else "normal"
        xml_sizes.setdefault(key, []).append(
            (os.path.basename(r["path"]), (r.get("xml") or {}).get("xml_doc_bytes")))
    # Bitstream layout check across all
    bit_ok = sum(bool((r.get("bitstream_layout") or {}).get("row_matches_expected")) and
                 bool((r.get("bitstream_layout") or {}).get("col_matches_expected"))
                 for r in results)
    payload_rt = [(os.path.basename(r["path"]), r.get("payload_roundtrip_identical"))
                  for r in results if "payload_roundtrip_identical" in r]
    full_rt = [(os.path.basename(r["path"]),
                {k: r["full_roundtrip"][k] for k in
                 ("payload_identical", "points_exact", "xml_semantic_equal",
                  "xml_diff_count", "file_size_source", "file_size_written")})
               for r in results if "full_roundtrip" in r]
    aggregate = {
        "file_count": len(files),
        "ok_count": ok_count,
        "failed_files": [{"path": r["path"], "errors": r["errors"]}
                         for r in results if not r["ok"]],
        "elapsed_s": round(time.time() - t0, 2),
        "field_widths_row_bits": widths,
        "field_widths_col_bits": col_widths,
        "block_point_counts": pc_set,
        "block_pads": pad_set,
        "payload_prefix16_distinct": prefixes,
        "record_counts_distinct_count": len(record_counts),
        "record_count_range": [min(record_counts), max(record_counts)] if record_counts else None,
        "row_maximums": row_maxes,
        "column_maximums": col_maxes,
        "prototype_field_sets": [list(x) for x in proto_fields],
        "child_sections_by_variant": {k: [list(s) for s in sorted(v)]
                                      for k, v in sections.items()},
        "bitstream_layout_expected_all": bit_ok == len(results),
        "payload_roundtrip_results": payload_rt,
        "full_roundtrip_results": full_rt,
        "xml_doc_bytes_range_by_variant": {
            k: [min(x[1] for x in v), max(x[1] for x in v)] for k, v in xml_sizes.items()
        },
        "warnings_count": sum(len(r.get("warnings", [])) for r in results),
    }
    out = {"aggregate": aggregate,
           "files": [
               {
                   "path": r["path"],
                   "ok": r["ok"],
                   "errors": r["errors"],
                   "warnings": r.get("warnings", []),
                   "header": r.get("header"),
                   "recordCount": (r.get("xml") or {}).get("recordCount"),
                   "rowMaximum": (r.get("xml") or {}).get("rowMaximum"),
                   "columnMaximum": (r.get("xml") or {}).get("columnMaximum"),
                   "row_bits": (r.get("field_widths") or {}).get("row_bits"),
                   "col_bits": (r.get("field_widths") or {}).get("col_bits"),
                   "block_count": (r.get("blocks") or {}).get("block_count"),
                   "block_point_counts": (r.get("blocks") or {}).get("block_point_counts_distinct"),
                   "block_pads": (r.get("blocks") or {}).get("pads"),
                   "trailing_payload_bytes": (r.get("blocks") or {}).get("trailing_bytes"),
                   "bitstream_row_ok": (r.get("bitstream_layout") or {}).get("row_matches_expected"),
                   "bitstream_col_ok": (r.get("bitstream_layout") or {}).get("col_matches_expected"),
                   "payload_cleaned_len": r.get("payload_cleaned_len"),
                   "last_field_minus_payload": r.get("last_field_minus_payload"),
                   "xml_doc_bytes": (r.get("xml") or {}).get("xml_doc_bytes"),
                   "xml_trailing_cleaned_bytes": (r.get("xml") or {}).get("xml_trailing_cleaned_bytes"),
                   "has_colour": (r.get("xml") or {}).get("has_colour"),
                   "has_thermal": (r.get("xml") or {}).get("has_thermal"),
                   "has_imu": (r.get("xml") or {}).get("has_imu"),
                   "has_images2D": (r.get("xml") or {}).get("has_images2D"),
                   "prototype_field_names": (r.get("xml") or {}).get("prototype_field_names"),
                   "child_sections": (r.get("xml") or {}).get("child_sections"),
                   "total_elements": (r.get("xml") or {}).get("total_elements"),
                   "payload_roundtrip_identical": r.get("payload_roundtrip_identical"),
                   "full_roundtrip": r.get("full_roundtrip"),
                   "decoded": r.get("decoded"),
                   "elapsed_s": r.get("elapsed_s"),
               } for r in results],
           }
    if json_out:
        L.save_json(json_out, out)
    return out


def cmd_verify_all(args):
    out = verify_all_impl(
        target_dir=args.target_dir, raw_dir=args.raw_dir,
        decode=not args.no_decode, roundtrip_n=args.roundtrip,
        roundtrip_files=args.roundtrip_files,
        full_roundtrip_n=args.full_roundtrip,
        variant=args.variant, json_out=args.out)
    agg = out["aggregate"]
    if args.json:
        _print_json(out)
    else:
        print(f"\nverified {agg['file_count']} files: ok={agg['ok_count']} "
              f"failed={len(agg['failed_files'])} elapsed={agg['elapsed_s']}s")
        print(f"  row bit widths: {agg['field_widths_row_bits']}, "
              f"col bit widths: {agg['field_widths_col_bits']}")
        print(f"  block point counts: {agg['block_point_counts']}, pads: {agg['block_pads']}")
        print(f"  payload prefix16 distinct: {agg['payload_prefix16_distinct']}")
        print(f"  recordCount range: {agg['record_count_range']} "
              f"(distinct={agg['record_counts_distinct_count']})")
        print(f"  rowMaximums: {agg['row_maximums']}  columnMaximums: {agg['column_maximums']}")
        print(f"  prototype field sets: {len(agg['prototype_field_sets'])}")
        print(f"  child sections by variant: {agg['child_sections_by_variant']}")
        print(f"  bitstream layout expected all: {agg['bitstream_layout_expected_all']}")
        print(f"  payload roundtrips: {agg['payload_roundtrip_results']}")
        print(f"  full roundtrips: {agg['full_roundtrip_results']}")
        print(f"  xml doc bytes range: {agg['xml_doc_bytes_range_by_variant']}")
        print(f"  warnings: {agg['warnings_count']}")
        if agg["failed_files"]:
            print("  FAILED:")
            for f in agg["failed_files"]:
                print("   ", os.path.basename(f["path"]), f["errors"][:3])
    return 0 if agg["ok_count"] == agg["file_count"] else 1


def cmd_stats(args):
    row_max = col_max = None
    if args.decode_source:
        pts = L.decode_points(args.decode_source)
        label = args.decode_source
    else:
        if not args.path:
            print("stats: provide a path or --decode-source", file=sys.stderr)
            return 2
        pts = L.normalize_points(L.read_points(args.path))
        label = args.path
        try:
            xs = L.xml_summary(args.path)
            row_max, col_max = xs.get("rowMaximum"), xs.get("columnMaximum")
        except Exception:
            pass
    res = L.point_stats(pts, row_max=row_max, col_max=col_max,
                        include_clusters=not args.no_clusters,
                        cluster_gap=args.cluster_gap)
    res["source"] = label
    if args.json:
        _emit(res, True, args.out)
    else:
        if args.out:
            L.save_json(args.out, res)
        print(f"{label}: {res['count']} points")
        rm = res["range_m"]
        print(f"  range: min={rm['min']:.6g} max={rm['max']:.6g} "
              f"median={rm['median']:.6g} mean={rm['mean']:.6g}")
        print(f"  buckets: {rm['buckets']}")
        it = res["intensity"]
        print(f"  intensity: min={it['min']:.6g} max={it['max']:.6g} "
              f"zero={it['zero']} lt0.01={it['lt_0.01']} lt0.05={it['lt_0.05']} "
              f"lt0.1={it['lt_0.1']}")
        g = res["grid"]
        print(f"  grid: rows {g['row_min']}..{g['row_max']} cols {g['col_min']}..{g['col_max']} "
              f"occupied={g['occupied_cells']}/{g['total_cells']} "
              f"({g['occupancy']:.4f}) rows_occ={g['rows_occupied']} cols_occ={g['cols_occupied']}")
        d = res["duplicates"]
        print(f"  duplicates: {d['duplicate_points']} points in {d['colliding_cells']} "
              f"cells (max mult {d['max_multiplicity']})")
        if "range_clusters" in res:
            rc = res["range_clusters"]
            print(f"  range clusters (gap={rc['gap']}): {rc['cluster_count']}")
            for c in rc["clusters"]:
                print(f"    {c['min']:.4f}..{c['max']:.4f} m: {c['count']}")
    return 0


def cmd_filter(args):
    if args.decode_source:
        pts = L.decode_points(args.decode_source)
        source = args.decode_source
    else:
        if not args.path:
            print("filter: provide a path or --decode-source", file=sys.stderr)
            return 2
        pts = L.normalize_points(L.read_points(args.path))
        source = args.path
    preset = getattr(args, "preset", None)
    if preset:
        overrides = _explicit_filter_overrides(args)
        out_pts, report = PL.apply_filter_preset(
            pts, preset=preset, config=overrides,
            target_threshold=getattr(args, "target_threshold", None),
            target_score_out=getattr(args, "target_score_out", None))
        if args.with_stats:
            report["stats_before"] = L.point_stats(pts)
            report["stats_after"] = L.point_stats(out_pts)
        report["source"] = source
    else:
        cfg = filter_config_from_args(args)
        out_pts, report = L.apply_filters(pts, cfg, compute_stats=args.with_stats)
        report["source"] = source
    if args.out:
        template = args.xml_template or (args.path if args.path else None)
        if not template:
            print("filter: --out requires --xml-template when input is --decode-source",
                  file=sys.stderr)
            return 2
        info = L.write_points_e57(args.out, out_pts, xml_template_path=template,
                                  scan_name=getattr(args, "name", None))
        report["written"] = {"path": args.out, **info}
        back = L.normalize_points(L.read_points(args.out))
        report["readback_exact"] = all(np.array_equal(out_pts[k], back[k])
                                       for k in L.REQUIRED_KEYS)
        if args.compare_target:
            cmp = L.compare_e57(args.out, args.compare_target)
            report["compare_to_target"] = cmp
    if args.json:
        _emit(report, True, args.report)
    else:
        if args.report:
            L.save_json(args.report, report)
        print(f"filter {source}: {report['input_count']} -> {report['output_count']} "
              f"(removed {report['removed_total']})")
        for s in report["stages"]:
            print(f"  {s['stage']}: -{s['removed']} ({s['before']} -> {s['after']})")
        if "written" in report:
            print(f"  wrote {report['written']['path']} "
                  f"readback_exact={report.get('readback_exact')}")
        if "compare_to_target" in report:
            c = report["compare_to_target"]
            print(f"  compare_to_target: produced={c['produced_count']} "
                  f"target={c['target_count']} pass={c['pass']}")
    return 0


def _resolve_pair_and_targets(args):
    pair = None
    if args.seq is not None and args.scan is not None:
        pair = L.find_pair(args.seq, args.scan, args.target_dir, args.raw_dir)
        if pair is None:
            raise ValueError(f"no target/raw pair for seq {args.seq} scan {args.scan}")
    target_path = args.target or (pair or {}).get(
        "thermal_path" if args.variant == "thermal" else "normal_path")
    bin_path = args.bin or (pair or {}).get("raw_bin")
    if args.target and target_path is None:
        target_path = args.target
    if not target_path:
        raise ValueError("could not resolve target E57 (use --seq/--scan or --target)")
    return pair, target_path, bin_path


def export_impl(args, verify_default=False):
    pair, target_path, bin_path = _resolve_pair_and_targets(args)
    if not os.path.exists(target_path):
        raise FileNotFoundError(target_path)
    decode_spec = args.decode_source
    if decode_spec is None:
        decode_spec = "raw" if bin_path else "target"
    # Decode
    t0 = time.time()
    ctx = {"normal_path": target_path, "thermal_path": target_path,
           "raw_bin": bin_path}
    if pair:
        ctx = {**pair, **ctx}
    pts = L.decode_points(decode_spec, pair=ctx, target_path=target_path,
                          allow_fallback=args.allow_fallback)
    decode_s = round(time.time() - t0, 3)
    n_decoded = len(pts["X"])

    # Optional filters
    cfg = filter_config_from_args(args)
    filter_report = None
    if _filter_is_active(cfg):
        pts, filter_report = L.apply_filters(pts, cfg, compute_stats=False)

    # Write E57
    t1 = time.time()
    template = args.xml_template or target_path
    info = L.write_points_e57(args.out, pts, xml_template_path=template,
                              scan_name=getattr(args, "name", None))
    write_s = round(time.time() - t1, 3)

    # Readback verification
    back = L.normalize_points(L.read_points(args.out))
    readback_exact = all(np.array_equal(pts[k], back[k]) for k in L.REQUIRED_KEYS)

    result = {
        "seq": (pair or {}).get("seq"),
        "scan": (pair or {}).get("scan"),
        "target_path": target_path,
        "raw_bin": bin_path,
        "decode_source": decode_spec,
        "decode_seconds": decode_s,
        "decoded_count": int(n_decoded),
        "filtered_count": int(len(pts["X"])),
        "filter_report": filter_report,
        "out_path": args.out,
        "write_info": info,
        "write_seconds": write_s,
        "readback_exact": bool(readback_exact),
    }

    do_compare = args.verify or verify_default
    if do_compare:
        t2 = time.time()
        # Reuse target points if the decode source was target replay to save IO
        target_pts = None
        if decode_spec.startswith("target") and filter_report is None:
            target_pts = back
        cmp = L.compare_e57(args.out, target_path, target_points=target_pts,
                            tol_xyz=args.tol_xyz, tol_intensity=args.tol_intensity)
        result["compare"] = cmp
        result["compare_seconds"] = round(time.time() - t2, 3)

    result["ok"] = bool(readback_exact and
                        (not do_compare or result["compare"]["pass"]["exact_replay"]))
    return result


def cmd_export(args):
    res = export_impl(args, verify_default=False)
    if args.json:
        _emit(res, True, args.out_report)
    else:
        if args.out_report:
            L.save_json(args.out_report, res)
        print(f"export {res['decode_source']} -> {res['out_path']}: "
              f"decoded={res['decoded_count']} filtered={res['filtered_count']} "
              f"readback_exact={res['readback_exact']} ok={res['ok']}")
        if res["filter_report"]:
            print("  filter stages:",
                  [(s["stage"], s["removed"]) for s in res["filter_report"]["stages"]])
        if "compare" in res:
            c = res["compare"]
            print(f"  compare: counts {c['produced_count']} vs {c['target_count']} "
                  f"pass={c['pass']}")
            if c.get("direct_order"):
                print(f"  direct_order: {c['direct_order']}")
    return 0 if res["ok"] else 1


def cmd_compare(args):
    target_pts = L.normalize_points(L.read_points(args.target)) if args.reuse_target else None
    res = L.compare_e57(args.produced, args.target,
                        tol_xyz=args.tol_xyz, tol_intensity=args.tol_intensity,
                        target_points=target_pts)
    if args.json:
        _emit(res, True, args.out)
    else:
        if args.out:
            L.save_json(args.out, res)
        print(f"compare {args.produced} vs {args.target}:")
        print(f"  counts: produced={res['produced_count']} target={res['target_count']} "
              f"equal={res['count_equal']}")
        if res.get("direct_order") and not res["direct_order"].get("skipped"):
            print(f"  direct_order: {res['direct_order']}")
        print(f"  key_match: {res['key_match']}")
        print(f"  grid_coverage: {res['grid_coverage']}")
        print(f"  pass: {res['pass']}")
    return 0 if res["pass"]["exact_replay"] else 1


def cmd_roundtrip(args):
    res = L.roundtrip_e57(args.path, out_path=args.out)
    if args.json:
        _emit(res, True, args.report)
    else:
        if args.report:
            L.save_json(args.report, res)
        print(f"roundtrip {args.path}: payload_identical={res['payload_identical']} "
              f"points_exact={res['points_exact']} "
              f"xml_semantic_equal={res['xml_semantic_equal']} "
              f"(diffs={res['xml_diff_count']})")
        print(f"  source header: {res['source_header']}")
        print(f"  written header: {res['written_header']}")
        print(f"  file sizes: {res['file_size_source']} -> {res['file_size_written']}")
        if res["xml_diffs_first"]:
            print(f"  xml diffs first: {res['xml_diffs_first'][:5]}")
    return 0 if (res["payload_identical"] and res["points_exact"]) else 1


def _select_pairs(disc, args):
    pairs = [p for p in disc["pairs"] if p["normal_path"] and p["raw_bin"]]
    if args.seq is not None:
        pairs = [p for p in pairs if p["seq"] == args.seq]
    if args.scan is not None:
        pairs = [p for p in pairs if p["scan"] == args.scan]
    if args.scans:
        wanted = set()
        for item in args.scans.split(","):
            a, b = item.strip().split("/")
            wanted.add((int(a), int(b)))
        pairs = [p for p in pairs if (p["seq"], p["scan"]) in wanted]
    if args.limit and args.limit < len(pairs):
        # keep smallest pair plus evenly spaced others
        pairs_sorted = sorted(pairs, key=lambda p: os.path.getsize(p["normal_path"]))
        smallest = pairs_sorted[0]
        rest = sorted(pairs, key=lambda p: (p["seq"], p["scan"]))
        if args.limit <= 1:
            pairs = [smallest]
        else:
            step = max(1, (len(rest) - 1) / (args.limit - 1)) if len(rest) > 1 else 1
            chosen = []
            for i in range(args.limit):
                p = rest[min(len(rest) - 1, int(round(i * step)))]
                if p not in chosen:
                    chosen.append(p)
            if smallest not in chosen:
                chosen[0] = smallest
            pairs = sorted(chosen, key=lambda p: (p["seq"], p["scan"]))
    return pairs


def cmd_batch(args):
    t0 = time.time()
    out = {"mode": args.mode}
    if args.mode == "verify":
        return cmd_verify_all(args)
    disc = L.discover_pairs(args.target_dir, args.raw_dir)
    pairs = _select_pairs(disc, args)

    if args.mode == "discover":
        out["discover"] = {k: v for k, v in disc.items() if k != "pairs"}
        out["selected_pairs"] = [
            {"seq": p["seq"], "scan": p["scan"], "raw_bin": p["raw_bin"],
             "normal": p["normal_path"], "thermal": p["thermal_path"]}
            for p in pairs
        ]
        _emit(out, args.json, args.out)
        return 0

    if args.mode == "stats":
        results = []
        for i, p in enumerate(pairs):
            for variant in (["normal", "thermal"] if args.both_variants else ["normal"]):
                path = p[variant + "_path"]
                if not path:
                    continue
                t1 = time.time()
                pts = L.normalize_points(L.read_points(path))
                try:
                    xs = L.xml_summary(path)
                    rmx, cmx = xs.get("rowMaximum"), xs.get("columnMaximum")
                except Exception:
                    rmx = cmx = None
                st = L.point_stats(pts, row_max=rmx, col_max=cmx,
                                   include_clusters=True)
                st["path"] = path
                st["seq"] = p["seq"]
                st["scan"] = p["scan"]
                st["variant"] = variant
                st["elapsed_s"] = round(time.time() - t1, 2)
                results.append(st)
                if not args.json:
                    rm = st["range_m"]
                    print(f"[stats {len(results)}] seq{p['seq']:03d} scan{p['scan']} "
                          f"{variant}: n={st['count']} range=[{rm['min']:.4g},{rm['max']:.4g}] "
                          f"buckets={rm['buckets']} I0={st['intensity']['zero']} "
                          f"dups={st['duplicates']['duplicate_points']} "
                          f"occ={st['grid']['occupancy']:.4f}", flush=True)
                del pts, st
                gc.collect()
        out["results"] = results
        out["elapsed_s"] = round(time.time() - t0, 2)
        if args.json:
            _emit(out, True, args.out)
        elif args.out:
            L.save_json(args.out, out)
        return 0

    if args.mode == "filter":
        cfg = filter_config_from_args(args)
        results = []
        for i, p in enumerate(pairs):
            path = p["thermal_path" if args.variant == "thermal" else "normal_path"]
            if not path:
                continue
            t1 = time.time()
            pts = L.normalize_points(L.read_points(path))
            fpts, rep = L.apply_filters(pts, cfg, compute_stats=True)
            entry = {
                "seq": p["seq"], "scan": p["scan"], "path": path,
                "filter_report": rep,
                "elapsed_s": round(time.time() - t1, 2),
            }
            if args.out_dir:
                os.makedirs(args.out_dir, exist_ok=True)
                op = os.path.join(args.out_dir,
                                  f"filtered_seq{p['seq']:03d}_scan{p['scan']}.e57")
                info = L.write_points_e57(op, fpts, xml_template_path=path)
                entry["written"] = {"path": op, **info}
            results.append(entry)
            if not args.json:
                print(f"[filter {i + 1}/{len(pairs)}] seq{p['seq']:03d} scan{p['scan']}: "
                      f"{rep['input_count']} -> {rep['output_count']} "
                      f"stages={[(s['stage'], s['removed']) for s in rep['stages']]} "
                      f"{entry['elapsed_s']}s", flush=True)
            del pts, fpts
            gc.collect()
        out["filter_config"] = cfg
        out["results"] = results
        out["elapsed_s"] = round(time.time() - t0, 2)
        if args.json:
            _emit(out, True, args.out)
        elif args.out:
            L.save_json(args.out, out)
        return 0

    if args.mode == "e2e":
        cfg = filter_config_from_args(args)
        results = []
        os.makedirs(args.out_dir, exist_ok=True)
        for i, p in enumerate(pairs):
            target_path = p["thermal_path" if args.variant == "thermal" else "normal_path"]
            if not target_path:
                continue
            out_path = os.path.join(
                args.out_dir,
                f"produced_seq{p['seq']:03d}_scan{p['scan']}"
                f"{'_thermal' if args.variant == 'thermal' else ''}.e57")
            t1 = time.time()
            ctx = {**p, "normal_path": target_path, "thermal_path": target_path}
            pts = L.decode_points(args.decode_source, pair=ctx,
                                  target_path=target_path,
                                  allow_fallback=args.allow_fallback)
            dec_n = len(pts["X"])
            frep = None
            if _filter_is_active(cfg):
                pts, frep = L.apply_filters(pts, cfg)
            info = L.write_points_e57(out_path, pts,
                                      xml_template_path=args.xml_template or target_path)
            back = L.normalize_points(L.read_points(out_path))
            readback_exact = all(np.array_equal(pts[k], back[k]) for k in L.REQUIRED_KEYS)
            cmp = L.compare_e57(out_path, target_path, target_points=None,
                                tol_xyz=args.tol_xyz, tol_intensity=args.tol_intensity)
            ok = bool(readback_exact and cmp["pass"]["exact_replay"])
            entry = {
                "seq": p["seq"], "scan": p["scan"], "variant": args.variant,
                "target_path": target_path, "out_path": out_path,
                "decode_source": args.decode_source,
                "decoded_count": int(dec_n), "written_count": int(len(pts["X"])),
                "write_info": info, "readback_exact": readback_exact,
                "compare_pass": cmp["pass"], "ok": ok,
                "elapsed_s": round(time.time() - t1, 2),
            }
            if frep:
                entry["filter_report"] = frep
            if not ok:
                entry["compare_key_match"] = cmp["key_match"]
                entry["compare_direct_order"] = cmp.get("direct_order")
            results.append(entry)
            if not args.json:
                print(f"[e2e {i + 1}/{len(pairs)}] seq{p['seq']:03d} scan{p['scan']}: "
                      f"decoded={dec_n} written={len(pts['X'])} "
                      f"readback={readback_exact} compare={cmp['pass']['exact_replay']} "
                      f"ok={ok} {entry['elapsed_s']}s", flush=True)
            del pts, back
            gc.collect()
        out["decode_source"] = args.decode_source
        out["results"] = results
        out["ok_count"] = sum(r["ok"] for r in results)
        out["elapsed_s"] = round(time.time() - t0, 2)
        if args.json:
            _emit(out, True, args.out)
        elif args.out:
            L.save_json(args.out, out)
        else:
            print(f"batch e2e: {out['ok_count']}/{len(results)} ok "
                  f"elapsed={out['elapsed_s']}s")
        return 0 if out["ok_count"] == len(results) else 1

    if args.mode in ("convert", "panorama", "undistort"):
        import contextlib
        from . import cli as _cli
        if not getattr(args, "out_dir", None):
            raise SystemExit(f"batch --mode {args.mode} requires --out-dir")
        os.makedirs(args.out_dir, exist_ok=True)
        parser = _cli.build_parser()
        results = []
        pairs_sel = pairs
        if args.mode in ("panorama", "undistort"):
            seen_seq = set()
            pairs_sel = []
            for p in pairs:
                if p["seq"] in seen_seq:
                    continue
                seen_seq.add(p["seq"]); pairs_sel.append(p)
        for i, p in enumerate(pairs_sel):
            seq, scan = int(p["seq"]), int(p["scan"])
            try:
                if args.mode == "convert":
                    out_path = os.path.join(
                        args.out_dir, f"blk360_seq{seq:03d}_scan{scan}.e57")
                    if getattr(args, "resume", True) and os.path.exists(out_path)                             and not getattr(args, "force", False):
                        results.append({"seq": seq, "scan": scan,
                                        "out": out_path, "skipped": True})
                        continue
                    argv = ["convert", p["raw_bin"], "--raw-dir", args.raw_dir,
                            "--out", out_path, "--preset",
                            getattr(args, "preset", "clean"),
                            "--target-dir", args.target_dir]
                    if getattr(args, "colour", None) is True:
                        argv.append("--colour")
                    elif getattr(args, "colour", None) is False:
                        argv.append("--no-colour")
                    argv.append("--json")
                elif args.mode == "panorama":
                    out_path = os.path.join(
                        args.out_dir,
                        f"panorama_seq{seq:03d}_scan{scan}.png")
                    if getattr(args, "resume", True) and os.path.exists(out_path)                             and not getattr(args, "force", False):
                        results.append({"seq": seq, "scan": scan,
                                        "out": out_path, "skipped": True})
                        continue
                    argv = ["panorama", "--seq", str(seq), "--scan", str(scan),
                            "--raw-dir", args.raw_dir, "--out", out_path, "--json"]
                else:
                    seq_dir = os.path.join(args.out_dir, f"seq{seq:03d}")
                    marker_file = os.path.join(seq_dir, ".done")
                    if getattr(args, "resume", True) and os.path.exists(marker_file)                             and not getattr(args, "force", False):
                        results.append({"seq": seq, "scan": scan, "out": seq_dir,
                                        "skipped": True})
                        continue
                    out_path = seq_dir
                    argv = ["undistort", "--seq", str(seq),
                            "--raw-dir", args.raw_dir,
                            "--out-dir", seq_dir, "--json"]
                if getattr(args, "dry_run", False):
                    results.append({"seq": seq, "scan": scan, "out": out_path,
                                    "dry_run": True, "argv": argv})
                    continue
                ns = parser.parse_args(argv)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = ns.func(ns)
                report_obj = None
                try:
                    report_obj = json.loads(buf.getvalue())
                except Exception:
                    pass
                if args.mode == "undistort" and rc == 0:
                    os.makedirs(out_path, exist_ok=True)
                    open(os.path.join(out_path, ".done"), "w").write("ok\n")
                results.append({"seq": seq, "scan": scan, "out": out_path,
                                "ok": rc == 0, "report": report_obj})
            except Exception as exc:
                results.append({"seq": seq, "scan": scan,
                                "error": f"{type(exc).__name__}: {exc}"})
            if not args.json:
                print(f"[batch {args.mode} {i + 1}/{len(pairs_sel)}] "
                      f"seq{seq:03d} scan{scan} -> {results[-1].get('out')}", flush=True)
        out["results"] = results
        out["ok_count"] = sum(1 for r in results
                              if r.get("ok") or r.get("skipped") or r.get("dry_run"))
        out["error_count"] = sum(1 for r in results if "error" in r)
        out["elapsed_s"] = round(time.time() - t0, 2)
        _emit(out, args.json, args.out)
        return 0 if out["error_count"] == 0 else 1

    if args.mode == "all":
        # verify-all style inspect + stats + filter + e2e on selected pairs
        raise SystemExit("batch --mode all is intentionally split: run verify-all, "
                         "batch --mode stats/filter/e2e separately")
    raise SystemExit(f"unknown batch mode {args.mode}")


# ---------------------------------------------------------------------------
# Colour / thermal / alignment / PLY commands
# ---------------------------------------------------------------------------


def _emit_report(obj, out_path=None):
    txt = json.dumps(obj, indent=2, default=L._json_default)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            f.write(txt + "\n")
    print(txt)


def _parse_seq_scan(path: str):
    m = re.search(r"seq(\d+)_scan(\d+)", os.path.basename(path))
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def _target_for(seq: int, scan: int, thermal: bool = False, target_dir: str = "target"):
    suffix = "_thermal.e57" if thermal else ".e57"
    p = os.path.join(target_dir, f"blk360_seq{seq:03d}_scan{scan}{suffix}")
    if os.path.exists(p):
        return p
    return None


def _seq_proto(seq: int, raw_dir: str):
    p = os.path.join(raw_dir, f"datasequence_{seq}.proto")
    if not os.path.exists(p):
        raise FileNotFoundError(f"datasequence proto not found for seq {seq}: {p}")
    return acl.parse_datasequence_proto(p)


def cmd_colour(args):
    t0 = time.time()
    e57 = args.file
    seq, scan = _parse_seq_scan(e57)
    if args.seq is not None:
        seq = args.seq
    if seq is None:
        raise SystemExit("could not infer sequence from filename; pass --seq N")
    seq_proto = _seq_proto(seq, args.raw_dir)
    items = [d for d in acl.inventory_raw(args.raw_dir) if d.get("sequence") == seq]
    photos = [d for d in items if d["kind"] == "photo" and d.get("photo")
              and d["photo"].get("cam_id") in (1, 2, 3)]
    if not photos:
        raise SystemExit(f"no RGB photo entries found for sequence {seq} in {args.raw_dir}")

    pts = acl.read_e57_points(e57)
    N = len(pts["X"])
    n = N if args.limit is None else min(int(args.limit), N)
    xyz = np.stack([pts["X"][:n], pts["Y"][:n], pts["Z"][:n]], axis=1).astype(np.float64)
    Q = acl.Q_FIT if args.q_fit else acl.Q_EXACT
    rgb, coloured, gains, metas, seam, dom = acl.recolour_scan(
        xyz, seq_proto, photos, args.raw_dir, Q=Q, hdr=args.hdr,
        mirror_u=not args.no_mirror, feather=args.feather,
        solve_gains=args.solve_gains, scale=args.scale,
        angle_power=args.angle_power,
        neutral="auto" if args.auto_neutral else None,
        occlusion=getattr(args, "occlusion", False),
        occlusion_tol=getattr(args, "occlusion_tol", 0.08),
    )
    photometric_profile = _load_photometric_profile(
        getattr(args, "photometric_profile", None))
    tune_report = None
    target_hint = args.compare_target
    if target_hint is None and scan is not None:
        target_hint = _target_for(seq, scan, thermal=False,
                                  target_dir=args.target_dir)
    if getattr(args, "tune_photometric", False):
        if not target_hint or not os.path.exists(target_hint):
            raise SystemExit("colour --tune-photometric: target E57 not found")
        tpts = acl.read_e57_points(target_hint)
        prof = acl.fit_photometric_profile_to_target(
            rgb, tpts, ours_row=pts["row"][:n], ours_col=pts["col"][:n])
        photometric_profile = prof
        tune_report = prof
    if photometric_profile is not None:
        rgb = acl.apply_photometric_profile(rgb, photometric_profile)
    grade = _grade_kwargs(args)
    if grade:
        from .image_io import apply_colour_grade
        rgb = apply_colour_grade(rgb, **grade)
    seam_grid = acl.seam_metric_grid(rgb, dom, pts["row"][:n], pts["col"][:n])

    report = {
        "command": "colour",
        "input": e57,
        "seq": seq,
        "scan": scan,
        "points": int(n),
        "photos_used": len(metas),
        "hdr": bool(args.hdr),
        "Q": "Q_FIT" if args.q_fit else "Q_EXACT",
        "mirror_u": not args.no_mirror,
        "feather": args.feather,
        "auto_neutral": bool(args.auto_neutral),
        "coloured_points": int(coloured.sum()),
        "coloured_fraction": float(coloured.mean()),
        "seam_metric": seam,
        "seam_metric_grid": seam_grid,
        "gains_mean": np.asarray(gains).mean(axis=0).tolist(),
    }
    if tune_report is not None:
        report["photometric_tuning"] = tune_report
    if photometric_profile is not None:
        report["photometric_profile"] = {
            k: photometric_profile.get(k)
            for k in ("kind", "gamma", "exposure", "white_balance", "gain",
                      "matrix", "offset", "contrast", "saturation",
                      "brightness", "metrics")
            if k in photometric_profile
        }
    if grade:
        report["colour_grade"] = grade

    # Alignment / accuracy vs a reference E57 (verification only).
    target = args.compare_target
    if target is None and scan is not None:
        target = _target_for(seq, scan, thermal=False, target_dir=args.target_dir)
    if target and os.path.exists(target):
        tpts = acl.read_e57_points(target)
        M = min(n, len(tpts["X"]))
        rng = np.random.default_rng(0)
        sub = rng.choice(M, min(args.align_points, M), replace=False)
        xyz_s = np.stack([pts["X"][sub], pts["Y"][sub], pts["Z"][sub]], axis=1).astype(np.float64)
        tgt_rgb = np.stack([tpts["R"][sub], tpts["G"][sub], tpts["B"][sub]], axis=1).astype(np.uint8)
        # alignment correlation: single-photo projected grey vs target grey
        align = acl.alignment_correlation(
            xyz_s, tgt_rgb, seq_proto, photos, args.raw_dir, Q=Q,
            mirror_u=not args.no_mirror,
            apply_distortion=not getattr(args, "no_lens_distortion", False))
        # full blend on the same subset for RGB error metrics
        if args.limit is None:
            rgb_s, w_s, _, _ = acl.recolour_points(
                xyz_s, seq_proto, photos, args.raw_dir, Q=Q, hdr=args.hdr,
                mirror_u=not args.no_mirror, feather=args.feather,
                solve_gains=args.solve_gains, scale=args.scale,
                angle_power=args.angle_power,
                apply_distortion=not getattr(args, "no_lens_distortion", False),
                occlusion=getattr(args, "occlusion", False),
                occlusion_tol=getattr(args, "occlusion_tol", 0.08))
        else:
            # reuse colours if subset was the prefix; otherwise recompute
            rgb_s, w_s, _, _ = acl.recolour_points(
                xyz_s, seq_proto, photos, args.raw_dir, Q=Q, hdr=args.hdr,
                mirror_u=not args.no_mirror, feather=args.feather,
                solve_gains=args.solve_gains, scale=args.scale,
                angle_power=args.angle_power,
                apply_distortion=not getattr(args, "no_lens_distortion", False),
                occlusion=getattr(args, "occlusion", False),
                occlusion_tol=getattr(args, "occlusion_tol", 0.08))
        seen = w_s.sum(1) > 0
        err = np.abs(rgb_s.astype(int) - tgt_rgb.astype(int))[seen]
        report["alignment"] = {
            "mean_corr": align["mean_corr"],
            "n_photos": align["n_photos"],
        }
        report["vs_target"] = {
            "target": target,
            "subset": int(len(sub)),
            "mean_abs_rgb": float(err.mean()) if err.size else 0.0,
            "exact_rgb_fraction": float((err.max(1) == 0).mean()) if err.size else 0.0,
            "target_coloured_fraction": float((tgt_rgb.max(1) > 0).mean()),
        }

    if not getattr(args, "out", None):
        args.out = os.path.splitext(e57)[0] + "_coloured.e57"
    if getattr(args, "calibration", None):
        cal = _load_calibration_file(args.calibration)
        if cal:
            report["calibration_file"] = {"path": args.calibration,
                                          "method": cal.get("method")}
    if args.out:
        out_pts = {k: (v[:n] if isinstance(v, np.ndarray) and len(v) == N else v)
                   for k, v in pts.items()}
        out_pts["R"] = rgb[:, 0].astype(np.uint8)
        out_pts["G"] = rgb[:, 1].astype(np.uint8)
        out_pts["B"] = rgb[:, 2].astype(np.uint8)
        template = args.xml_template
        if template is None and scan is not None:
            template = _target_for(seq, scan, thermal=False, target_dir=args.target_dir)
        if template is None:
            template = e57
        info = L.write_points_e57(args.out, out_pts, xml_template_path=template,
                                  scan_name=getattr(args, "name", None))
        report["output"] = args.out
        report["output_bytes"] = int(os.path.getsize(args.out)) if os.path.exists(args.out) else 0
        report["write_info"] = {k: info.get(k) for k in ("record_count", "payload_len")
                                if isinstance(info, dict) and k in info}
    pout = getattr(args, "photometric_out", None)
    if pout:
        _write_profile_json(pout, tune_report or photometric_profile)
        if tune_report is not None or photometric_profile is not None:
            report["photometric_profile_out"] = pout
    report["elapsed_s"] = round(time.time() - t0, 2)
    _emit_report(report, args.report)
    return 0





def _load_photometric_profile(path):
    if not path:
        return None
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"photometric profile must be a JSON object: {path}")
    return dict(data)


def _grade_kwargs(args):
    g = {}
    if getattr(args, "gamma", 1.0) != 1.0:
        g["gamma"] = float(args.gamma)
    if getattr(args, "contrast", 1.0) != 1.0:
        g["contrast"] = float(args.contrast)
    if getattr(args, "saturation", 1.0) != 1.0:
        g["saturation"] = float(args.saturation)
    if getattr(args, "brightness", 0.0) != 0.0:
        g["brightness"] = float(args.brightness)
    tm = getattr(args, "tone_map", "none")
    if tm and tm != "none":
        g["tone_map"] = tm
        g["tone_exposure"] = float(getattr(args, "tone_exposure", 1.0))
    return g


def _write_profile_json(path, profile):
    if not path or profile is None:
        return
    from .tools import atomic_output
    with atomic_output(path) as tmp:
        with open(tmp, "w") as f:
            json.dump(profile, f, indent=2)


def _load_calibration_file(path):
    if not path:
        return None
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"calibration file must contain a JSON object: {path}")
    cal = dict(data)
    if "range_b" not in cal and "range_offsets" in cal:
        cal["range_b"] = cal["range_offsets"]
    if "beta_c0" not in cal and "delta_beta" in cal:
        from .raw import BETA_C0
        cal["beta_c0"] = float(BETA_C0) - float(cal["delta_beta"])
    return cal


def cmd_convert(args):
    t0 = time.time()
    raw_dir = args.raw_dir
    bin_path = args.bin
    seq = args.seq
    scan = args.scan
    if bin_path is None:
        if scan is None:
            raise SystemExit("convert: provide a .bin path or --scan/--seq")
        bin_path = os.path.join(raw_dir, f"dataentry_{scan}.bin")
    if not os.path.exists(bin_path):
        raise SystemExit(f"convert: raw bin not found: {bin_path}")
    if seq is None or scan is None:
        proto = os.path.splitext(bin_path)[0] + ".proto"
        if os.path.exists(proto):
            meta = L.parse_dataentry_proto(proto)
            if seq is None:
                seq = meta.get("seq")
            if scan is None:
                scan = meta.get("scan") or meta.get("entry_id")
    if not getattr(args, "out", None):
        if seq is not None and scan is not None:
            args.out = f"blk360_seq{int(seq):03d}_scan{int(scan)}.e57"
        else:
            args.out = os.path.splitext(bin_path)[0] + ".e57"
    filters = None
    preset = getattr(args, "preset", None)
    filters = _explicit_filter_overrides(args) if hasattr(args, "range_min") else None
    if filters is not None and not filters:
        filters = None
    do_colour = args.colour
    if do_colour is None:
        do_colour = False
        if acl.jpeg12_backend() is not None and seq is not None:
            items = acl.inventory_raw(raw_dir)
            do_colour = any(
                d.get("sequence") == seq and d.get("kind") == "photo"
                and d.get("photo")
                and d["photo"].get("cam_id") in (1, 2, 3)
                for d in items)
    calibration = _load_calibration_file(getattr(args, "calibration", None))
    if calibration is not None:
        calibration["method"] = calibration.get("method", "calibration_file")
    elif args.auto_calibrate and not args.fit_to:
        calibration = PL.auto_fit_calibration(
            raw_dir, seq, scan=scan, target_dir=args.target_dir)
    photo_profile = _load_photometric_profile(
        getattr(args, "photometric_profile", None))
    tune_target = None
    if getattr(args, "tune_photometric", False):
        if seq is None or scan is None:
            raise SystemExit("convert --tune-photometric needs seq/scan")
        tune_target = _target_for(seq, scan, thermal=False,
                                  target_dir=args.target_dir)
        if not tune_target or not os.path.exists(tune_target):
            raise SystemExit("convert --tune-photometric: target E57 not found")
    grade = _grade_kwargs(args)
    try:
        rep = PL.convert_raw_to_e57(
            bin_path, args.out, seq=seq, scan=scan, raw_dir=raw_dir,
            filters=filters, preset=preset, colour=bool(do_colour),
            thermal=args.thermal, hdr=args.hdr, solve_gains=args.solve_gains,
            fit_to=args.fit_to, calibration=calibration,
            metadata=not args.no_metadata,
            xml_template_path=args.xml_template, progress=args.progress,
            auto_neutral=args.auto_neutral, scan_name=args.name,
            apply_distortion=not getattr(args, "no_lens_distortion", False),
            occlusion=getattr(args, "occlusion", False),
            occlusion_tol=getattr(args, "occlusion_tol", 0.08),
            photometric_profile=photo_profile, tune_to_target=tune_target,
            grade=grade or None, geometry=getattr(args, "geometry", None),
            check_alignment=getattr(args, "check_alignment", True),
            correct_alignment=getattr(args, "correct_alignment", False),
            range_smoothing=getattr(args, "range_smoothing", False),
            signal_ranges=getattr(args, "signal_ranges", None),
        )
    except Exception as exc:
        raise
    if getattr(args, "colour", None) is False and seq is not None:
        # Explicit --no-colour is allowed, but make the black-RGB consequence
        # visible in the report when RGB photos are actually available.
        try:
            has_photos = any(
                d.get("sequence") == int(seq) and d.get("kind") == "photo"
                and d.get("photo") and d["photo"].get("cam_id") in (1, 2, 3)
                for d in acl.inventory_raw(raw_dir))
        except Exception:
            has_photos = False
        if has_photos:
            rep.setdefault("warnings", []).append(
                "colour disabled explicitly with --no-colour; output RGB "
                "channels are black even though RGB photos are available")
    pout = getattr(args, "photometric_out", None)
    if pout:
        prof = rep.get("photometric_tuning") or photo_profile
        _write_profile_json(pout, prof)
        if prof is not None:
            rep["photometric_profile_out"] = pout
    rep["command"] = "convert"
    rep["elapsed_s"] = round(time.time() - t0, 2)
    _emit_report(rep, args.report)
    return 0


def _find_scan_bin(raw_dir, seq=None, scan=None):
    if scan is not None:
        p = os.path.join(raw_dir, f"dataentry_{scan}.bin")
        if os.path.exists(p):
            return p, seq, scan
    items = acl.inventory_raw(raw_dir)
    cands = [d for d in items if d.get("kind") == "scan"]
    if seq is not None:
        cands = [d for d in cands if d.get("sequence") == seq]
    if not cands:
        raise FileNotFoundError("no scan capture found in raw dir")
    d = cands[0]
    eid = int(d["entry_id"])
    return os.path.join(raw_dir, f"dataentry_{eid}.bin"), int(d.get("sequence")), eid


def cmd_calibrate(args):
    refine = bool(getattr(args, "refine", True))
    if getattr(args, "multi", False):
        items = [d for d in acl.inventory_raw(args.raw_dir)
                 if d.get("kind") == "scan"]
        if args.seq is not None:
            items = [d for d in items if d.get("sequence") == int(args.seq)]
        if args.scan is not None:
            items = [d for d in items if int(d["entry_id"]) == int(args.scan)]
        pairs = []
        for d in items:
            seq_d = d.get("sequence")
            scan_d = int(d["entry_id"])
            if seq_d is None:
                continue
            tp = os.path.join(
                args.target_dir,
                f"blk360_seq{int(seq_d):03d}_scan{scan_d}.e57")
            if os.path.exists(tp):
                pairs.append((os.path.join(
                    args.raw_dir, f"dataentry_{scan_d}.bin"), tp))
        if not pairs:
            raise SystemExit("calibrate --multi: no raw scan/target pairs found")
        bundle = PL.fit_calibration_multiscan(pairs, refine=refine)
        bundle["command"] = "calibrate"
        bundle["raw_dir"] = args.raw_dir
        bundle["target_dir"] = args.target_dir
        _emit_report(bundle, args.out)
        return 0
    bin_path = args.bin
    seq, scan = args.seq, args.scan
    if bin_path is None:
        bin_path, seq, scan = _find_scan_bin(args.raw_dir, seq=seq, scan=scan)
    target = args.target
    if target is None:
        if seq is None or scan is None:
            proto = os.path.splitext(bin_path)[0] + ".proto"
            if os.path.exists(proto):
                meta = L.parse_dataentry_proto(proto)
                seq = meta.get("seq")
                scan = meta.get("scan") or meta.get("entry_id")
        p = os.path.join(args.target_dir,
                         f"blk360_seq{int(seq):03d}_scan{int(scan)}.e57")
        if os.path.exists(p):
            target = p
    if target is not None and os.path.exists(target) and not args.metadata_only:
        fit = PL.fit_calibration_from_files(
            bin_path, target_path=target,
            scan_index=getattr(args, "scan_index", None), refine=refine)
        fit.setdefault("method", "target_fit")
    else:
        from .scanner_calibration import calibrate_scan
        fit, notes = calibrate_scan(bin_path, raw_dir=args.raw_dir, seq=seq)
        if notes:
            fit["warnings"] = notes
    rep = {"command": "calibrate", "bin": bin_path, "target": target,
           "sequence": seq, "scan": scan, **fit}
    _emit_report(rep, args.out)
    return 0

def _write_panorama_file(out, rgb, width, height, bit_depth=8):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    low = out.lower()
    if low.endswith(".ppm"):
        with open(out, "wb") as f:
            f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
            f.write(rgb.tobytes())
    elif low.endswith((".jpg", ".jpeg")):
        tmp = tempfile.NamedTemporaryFile(suffix=".ppm", delete=False)
        tmp.close()
        try:
            with open(tmp.name, "wb") as f:
                f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
                f.write(rgb.tobytes())
            from .tools import find_ffmpeg
            ffmpeg = find_ffmpeg()
            subprocess.run([ffmpeg, "-y", "-loglevel", "error",
                            "-i", tmp.name, "-q:v", "2", out], check=True)
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
    else:
        acl.write_png_rgb(out, rgb, bit_depth=bit_depth)
    return out


def _panorama_one(seq, scan, out, args, raw_dir, seq_proto=None, items=None):
    t0 = time.time()
    if seq_proto is None:
        seq_proto = _seq_proto(seq, raw_dir)
    if items is None:
        items = [d for d in acl.inventory_raw(raw_dir)
                 if d.get("sequence") == seq]
    depth_grid = None
    depth_scan = None
    depth_error = None
    pano_cal = _load_calibration_file(getattr(args, "calibration", None))
    if not args.no_depth:
        scans = [d for d in items if d.get("kind") == "scan"]
        if scans:
            depth_scan = int(scans[0]["entry_id"])
            bin_path = os.path.join(raw_dir, f"dataentry_{depth_scan}.bin")
            if os.path.exists(bin_path):
                try:
                    depth_grid, _cache_path = acl.load_or_build_depth_grid_from_raw(
                        raw_dir, seq, depth_scan, width=args.depth_width,
                        cache_dir=getattr(args, "depth_cache_dir", None),
                        calibration=pano_cal)
                except Exception as exc:
                    depth_error = f"{type(exc).__name__}: {exc}"
    from .sequence import level_rotation
    rotation = level_rotation(raw_dir, seq) if args.level else None
    if args.thermal:
        thermal = [d for d in items if d.get("kind") == "thermal"
                   and d.get("photo")]
        if not thermal:
            raise SystemExit(f"no thermal entries found for sequence {seq}")
        from . import pano_extras as px
        rgb, coverage, rep = px.render_thermal_panorama(
            seq_proto, thermal, raw_dir, width=args.width, height=args.height,
            mirror_u=args.mirror_u, depth_grid=depth_grid,
            radiometric=not getattr(args, "no_thermal_radiometric", False),
            rotation=rotation)
    else:
        photos = [d for d in items if d["kind"] == "photo" and d.get("photo")
                  and d["photo"].get("cam_id") in (1, 2, 3)]
        if not photos:
            raise SystemExit(f"no RGB photo entries found for sequence {seq} in {raw_dir}")
        neutral = "auto" if args.auto_neutral else None
        rgb, coverage, rep = acl.render_panorama(
            seq_proto, photos, raw_dir,
            width=args.width, height=args.height,
            hdr=args.hdr, mirror_u=not args.no_mirror,
            feather=args.feather, angle_power=args.angle_power,
            solve_gains=args.solve_gains, scale=args.scale,
            max_photos=args.max_photos, depth_grid=depth_grid,
            sharpen=args.sharpen, blend_mode=args.blend_mode,
            neutral=neutral, gamma=args.gamma, contrast=args.contrast,
            saturation=args.saturation, brightness=args.brightness,
            lat_min=args.lat_min, lat_max=args.lat_max,
            tone_map=args.tone_map, tone_exposure=args.tone_exposure,
            denoise=args.denoise, denoise_passes=args.denoise_passes,
            tile_rows=getattr(args, "tile_rows", None),
            apply_distortion=not getattr(args, "no_lens_distortion", False),
            rotation=rotation,
        )
    _write_panorama_file(out, rgb, args.width, args.height,
                         bit_depth=args.bit_depth)
    rep.update({
        "command": "panorama",
        "sequence": int(seq),
        "scan": int(scan) if scan is not None else None,
        "depth_scan": depth_scan,
        "depth_grid_used": bool(depth_grid is not None),
        "depth_error": depth_error,
        "levelled": rotation is not None,
        "output": out,
        "output_bytes": int(os.path.getsize(out)) if os.path.exists(out) else 0,
        "elapsed_s": round(time.time() - t0, 2),
    })
    if args.html_out and not args.all and not args.seqs:
        from . import pano_extras as px
        px.write_panorama_html(args.html_out, out,
                               title=f"BLK360 seq{seq:03d} scan{scan}")
        rep["html_output"] = args.html_out
    if args.cubemap_dir and not args.all and not args.seqs:
        from . import pano_extras as px
        faces = px.equirect_to_cubemap(rgb, coverage, face_size=args.face_size)
        os.makedirs(args.cubemap_dir, exist_ok=True)
        paths = []
        for name, face in faces.items():
            fp = os.path.join(args.cubemap_dir, f"face_{name}.png")
            acl.write_png_rgb(fp, face, bit_depth=args.bit_depth)
            paths.append(fp)
        rep["cubemap_faces"] = paths
    if args.stereo_out and not args.all and not args.seqs:
        from . import pano_extras as px
        srgb, scov = px.equirect_to_stereographic(
            rgb, coverage, size=args.stereo_size, fov_deg=args.stereo_fov,
            center_lon=math.radians(args.stereo_lon),
            center_lat=math.radians(args.stereo_lat),
            out_width=args.stereo_width, out_height=args.stereo_height)
        _write_panorama_file(args.stereo_out, srgb, srgb.shape[1],
                             srgb.shape[0], bit_depth=args.bit_depth)
        rep["stereo_output"] = args.stereo_out
        rep["stereo_coverage"] = float(scov.mean())
    return rep


def cmd_panorama(args):
    raw_dir = args.raw_dir
    # Batch modes.
    if args.all or args.seqs:
        if not args.out_dir:
            raise SystemExit("panorama batch mode requires --out-dir")
        items_all = acl.inventory_raw(raw_dir)
        if args.seqs:
            seqs = [int(x) for x in args.seqs.replace(" ", "").split(",") if x]
        else:
            seqs = sorted({int(d["sequence"]) for d in items_all
                           if d.get("sequence") is not None and d.get("kind") == "scan"})
        reports = []
        os.makedirs(args.out_dir, exist_ok=True)
        for sq in seqs:
            proto = os.path.join(raw_dir, f"datasequence_{sq}.proto")
            if not os.path.exists(proto):
                continue
            items = [d for d in items_all if d.get("sequence") == sq]
            scans = [d for d in items if d.get("kind") == "scan"]
            scan = int(scans[0]["entry_id"]) if scans else None
            out = os.path.join(
                args.out_dir,
                f"panorama_seq{sq:03d}_scan{scan}_{args.width}x{args.height}.png")
            try:
                rep = _panorama_one(sq, scan, out, args, raw_dir,
                                    seq_proto=acl.parse_datasequence_proto(proto),
                                    items=items)
                reports.append(rep)
            except Exception as exc:
                reports.append({"sequence": sq, "error": f"{type(exc).__name__}: {exc}"})
        if args.contact_sheet:
            paths = [r["output"] for r in reports if r.get("output")
                     and os.path.exists(r["output"])]
            if paths:
                acl.make_contact_sheet(paths, args.contact_sheet)
                summary_contact = args.contact_sheet
            else:
                summary_contact = None
        else:
            summary_contact = None
        summary = {"command": "panorama_batch", "count": len(reports),
                   "contact_sheet": summary_contact, "panoramas": reports}
        _emit_report(summary, args.report)
        return 0
    seq = args.seq
    scan = args.scan
    items_all = acl.inventory_raw(raw_dir)
    if seq is None and scan is not None:
        proto = os.path.join(raw_dir, f"dataentry_{scan}.proto")
        if os.path.exists(proto):
            seq = acl.parse_dataentry_proto(proto).get("sequence")
    if seq is None:
        raise SystemExit("panorama: pass --seq N or --scan M")
    items = [d for d in items_all if d.get("sequence") == seq]
    if scan is None:
        scans = [d for d in items if d.get("kind") == "scan"]
        if scans:
            scan = int(scans[0]["entry_id"])
    if not args.out:
        args.out = (f"panorama_seq{int(seq):03d}_scan{scan}_"
                    f"{int(args.width)}x{int(args.height)}.png")
    rep = _panorama_one(seq, scan, args.out, args, raw_dir, items=items)
    _emit_report(rep, args.report)
    return 0

def cmd_thermal(args):
    t0 = time.time()
    e57 = args.file
    seq, scan = _parse_seq_scan(e57)
    if args.seq is not None:
        seq = args.seq
    if seq is None:
        raise SystemExit("could not infer sequence from filename; pass --seq N")
    seq_proto = _seq_proto(seq, args.raw_dir)
    items = [d for d in acl.inventory_raw(args.raw_dir) if d.get("sequence") == seq]
    thermal = [d for d in items if d["kind"] == "thermal" and d.get("photo")]
    if not thermal:
        raise SystemExit(f"no thermal entries found for sequence {seq}")
    pts = acl.read_e57_points(e57)
    N = len(pts["X"])
    n = N if args.limit is None else min(int(args.limit), N)
    xyz = np.stack([pts["X"][:n], pts["Y"][:n], pts["Z"][:n]], axis=1).astype(np.float64)
    rgb, seen = acl.thermal_colours(xyz, seq_proto, thermal, args.raw_dir,
                                    mirror_u=args.mirror_u, rule=args.rule)
    report = {
        "command": "thermal",
        "input": e57,
        "seq": seq,
        "scan": scan,
        "points": int(n),
        "frames": len(thermal),
        "coloured_points": int(seen.sum()),
        "coloured_fraction": float(seen.mean()),
        "rule": args.rule,
        "mirror_u": bool(args.mirror_u),
    }
    target = args.compare_target
    if target is None and scan is not None:
        target = _target_for(seq, scan, thermal=True, target_dir=args.target_dir)
    if target and os.path.exists(target):
        tpts = acl.read_e57_points(target)
        M = min(n, len(tpts["X"]))
        tgt = np.stack([tpts["R"][:M], tpts["G"][:M], tpts["B"][:M]], axis=1).astype(np.uint8)
        tgt_col = ~((tgt[:, 0] == 96) & (tgt[:, 1] == 96) & (tgt[:, 2] == 96))
        rep_col = ~((rgb[:M, 0] == 96) & (rgb[:M, 1] == 96) & (rgb[:M, 2] == 96))
        both = tgt_col & rep_col
        report["vs_target"] = {
            "target": target,
            "target_coloured_fraction": float(tgt_col.mean()),
            "exact_on_both_coloured": float((rgb[:M][both] == tgt[both]).all(1).mean()) if both.any() else 0.0,
            "coloured_overlap": int(both.sum()),
        }
    if not getattr(args, "out", None):
        args.out = os.path.splitext(e57)[0] + "_thermal_coloured.e57"
    if args.out:
        out_pts = {k: (v[:n] if isinstance(v, np.ndarray) and len(v) == N else v)
                   for k, v in pts.items()}
        out_pts["R"] = rgb[:, 0].astype(np.uint8)
        out_pts["G"] = rgb[:, 1].astype(np.uint8)
        out_pts["B"] = rgb[:, 2].astype(np.uint8)
        template = args.xml_template
        if template is None and scan is not None:
            template = _target_for(seq, scan, thermal=True, target_dir=args.target_dir)
        if template is None:
            template = e57
        L.write_points_e57(args.out, out_pts, xml_template_path=template)
        report["output"] = args.out
    report["elapsed_s"] = round(time.time() - t0, 2)
    _emit_report(report, args.report)
    return 0


def cmd_align(args):
    e57 = args.file
    seq, scan = _parse_seq_scan(e57)
    if args.seq is not None:
        seq = args.seq
    if seq is None:
        raise SystemExit("could not infer sequence from filename; pass --seq N")
    seq_proto = _seq_proto(seq, args.raw_dir)
    items = [d for d in acl.inventory_raw(args.raw_dir) if d.get("sequence") == seq]
    photos = [d for d in items if d["kind"] == "photo" and d.get("photo")
              and d["photo"].get("cam_id") in (1, 2, 3)]
    pts = acl.read_e57_points(e57)
    N = len(pts["X"])
    rng = np.random.default_rng(0)
    sub = rng.choice(N, min(args.align_points, N), replace=False)
    xyz = np.stack([pts["X"][sub], pts["Y"][sub], pts["Z"][sub]], axis=1).astype(np.float64)
    tgt = np.stack([pts["R"][sub], pts["G"][sub], pts["B"][sub]], axis=1).astype(np.uint8)
    Q = acl.Q_FIT if args.q_fit else acl.Q_EXACT
    res = acl.alignment_correlation(
        xyz, tgt, seq_proto, photos, args.raw_dir, Q=Q,
        mirror_u=not args.no_mirror,
        apply_distortion=not getattr(args, "no_lens_distortion", False))
    print(json.dumps({
        "input": e57, "seq": seq, "scan": scan,
        "Q": "Q_FIT" if args.q_fit else "Q_EXACT",
        "mirror_u": not args.no_mirror,
        "mean_corr": res["mean_corr"], "n_photos": res["n_photos"],
        "per_photo": res["per_photo"],
    }, indent=2, default=_json_default))
    return 0


def cmd_merge(args):
    from . import registration as REG
    paths = list(args.inputs)
    if len(paths) < 1:
        raise SystemExit("merge: provide at least one E57/C? path")
    stream = bool(args.out) and not getattr(args, "no_stream", False)
    if args.global_register:
        merged, rep = REG.merge_scans_global(
            paths, out_path=args.out, max_points=args.max_points,
            min_overlap=args.min_overlap, loop_closure=not args.no_loop_closure,
            xml_template_path=args.xml_template,
            offset_rows=not args.no_row_offset,
            stream_output=stream)
    elif args.icp and len(paths) >= 2:
        merged, rep = REG.register_and_merge_e57(
            paths, out_path=args.out, icp=True, max_points=args.max_points,
            xml_template_path=args.xml_template,
            offset_rows=not args.no_row_offset,
            stream_output=stream)
    else:
        transforms = None
        if args.transforms:
            transforms = [np.load(t).tolist() for t in args.transforms]
        if stream:
            merged, rep = REG.merge_point_clouds_streaming(
                paths, transforms=transforms, out_path=args.out,
                xml_template_path=args.xml_template,
                offset_rows=not args.no_row_offset)
        else:
            clouds = [L.read_points(p) for p in paths]
            merged, rep = REG.merge_point_clouds(
                clouds, transforms=transforms, out_path=args.out,
                xml_template_path=args.xml_template,
                offset_rows=not args.no_row_offset)
    out = {"command": "merge", "inputs": paths, "streamed": bool(
        rep.get("streamed", False)), **rep}
    _emit_report(out, args.report)
    return 0


def cmd_undistort(args):
    from .image_io import write_jpeg_rgb
    t0 = time.time()
    raw_dir = args.raw_dir
    seq = args.seq
    if seq is None:
        raise SystemExit("undistort: pass --seq N")
    seq_proto = _seq_proto(seq, raw_dir)
    cams = [int(x) for x in args.camera.split(",")] if args.camera else [1, 2, 3]
    items = [d for d in acl.inventory_raw(raw_dir)
             if d.get("sequence") == seq and d.get("kind") == "photo"
             and d.get("photo") and d["photo"].get("cam_id") in cams]
    if args.max_photos is not None:
        items = items[:int(args.max_photos)]
    if not items:
        raise SystemExit(f"undistort: no JPEG photo entries found for sequence {seq}")
    os.makedirs(args.out_dir, exist_ok=True)
    files = []
    coverages = []
    bs = max(1, int(args.batch_size))
    for start in range(0, len(items), bs):
        chunk = items[start:start + bs]
        paths = [os.path.join(raw_dir, f"dataentry_{d['entry_id']}.bin")
                 for d in chunk]
        imgs = acl.decode_jpeg12_batch(paths)
        for d, img in zip(chunk, imgs):
            cid = int(d["photo"]["cam_id"])
            cal = seq_proto["cameras"][cid]
            rect, cov = acl.undistort_image(
                img, cal, fill=0,
                auto_scale=getattr(args, "auto_scale", True))
            ext = "png" if args.format == "png" else "jpg"
            out = os.path.join(
                args.out_dir,
                f"dataentry_{d['entry_id']}_cam{cid}_undistorted.{ext}")
            if getattr(args, "develop", False):
                wb = (d["photo"].get("white_balance_r", 1.0),
                      d["photo"].get("white_balance_g", 1.0),
                      d["photo"].get("white_balance_b", 1.0))
                planes_f = rect[:3].astype(np.float32)
                cam_rgb = acl.camera_rgb_from_raw(planes_f, cal=cal,
                                                  white_balance=wb)
                cm = cal.get("colour_matrix")
                if cm is not None:
                    rgb8 = acl.apply_colour_matrix(cam_rgb, cm, 0.16,
                                                   neutral=(1.0, 1.0, 1.0))
                else:
                    rgb8 = np.clip(np.round(cam_rgb / 16.0), 0, 255).astype(np.uint8)
            else:
                rgb8 = np.clip(rect[:3].transpose(1, 2, 0) >> 4, 0, 255).astype(np.uint8)
            if args.format == "png":
                from .image_io import write_png16_rgb
                rgb16 = np.clip(rect[:3].transpose(1, 2, 0).astype(np.uint32) << 4,
                                0, 65535).astype(np.uint16)
                if getattr(args, "develop", False):
                    rgb16 = (rgb8.astype(np.uint16) * 257)
                write_png16_rgb(out, rgb16)
            else:
                write_jpeg_rgb(out, rgb8)
            files.append(out)
            coverages.append(float(cov.mean()))
    rep = {
        "command": "undistort",
        "sequence": int(seq),
        "raw_dir": raw_dir,
        "out_dir": args.out_dir,
        "format": args.format,
        "count": len(files),
        "files": files,
        "coverage_mean": float(np.mean(coverages)) if coverages else 0.0,
        "lens_distortion": True,
        "elapsed_s": round(time.time() - t0, 2),
    }
    _emit_report(rep, args.report)
    return 0


def cmd_html3d(args):
    from . import pano_extras as px
    from .image_io import atomic_output
    from .e57read import sample_points, list_scans
    scans = list_scans(args.file)
    _scan_idx = int(getattr(args, "scan_index", 0) or 0)
    if args.max_points and scans:
        pts = sample_points(args.file, max_points=int(args.max_points) * 2,
                            scan_index=_scan_idx)
    else:
        pts = acl.read_e57_points(args.file)
    out = args.out or (os.path.splitext(args.file)[0] + ".html")
    px.write_pointcloud_html(out, pts, max_points=args.max_points,
                             title=args.title or os.path.basename(args.file))
    rep = {"command": "html3d", "input": args.file, "output": out,
           "max_points": int(args.max_points),
           "bytes": int(os.path.getsize(out))}
    _emit_report(rep, args.report)
    return 0


def cmd_cache(args):
    import tempfile
    cache_dir = (args.dir or os.environ.get("BLK360TOOL_CACHE_DIR")
                 or os.path.join(tempfile.gettempdir(), "blk360tool-cache"))
    files = []
    if os.path.isdir(cache_dir):
        for fn in sorted(os.listdir(cache_dir)):
            p = os.path.join(cache_dir, fn)
            if os.path.isfile(p):
                files.append({"name": fn, "bytes": os.path.getsize(p)})
    total = sum(f["bytes"] for f in files)
    removed = 0
    freed = 0
    if args.clean:
        for f in files:
            if f["name"].startswith(("depth_", "calibration_", "jpeg_")) or f["name"].endswith(".part"):
                try:
                    os.unlink(os.path.join(cache_dir, f["name"]))
                    removed += 1
                    freed += f["bytes"]
                except OSError:
                    pass
        files = [f for f in files if not (
            f["name"].startswith(("depth_", "calibration_", "jpeg_"))
            or f["name"].endswith(".part"))]
    out = {"command": "cache", "cache_dir": cache_dir,
           "file_count": len(files), "total_bytes": total if not args.clean
           else sum(f["bytes"] for f in files),
           "files": files if not args.clean else [],
           "cleaned": bool(args.clean), "removed": removed, "freed_bytes": freed}
    _emit_report(out, args.report)
    return 0


def cmd_ply(args):
    from .e57read import list_scans, iter_read_points
    from .tools import atomic_output
    scans = list_scans(args.file)
    if not scans:
        raise SystemExit(f"ply: no data3D scans in {args.file}")
    scan_index = int(getattr(args, "scan_index", 0) or 0)
    if scan_index < 0 or scan_index >= len(scans):
        raise SystemExit(f"ply: scan index {scan_index} out of range "
                         f"({len(scans)} scans)")
    sc = scans[scan_index]
    total = sc.get("record_count")
    if total is None:
        total = sum(len(c["X"]) for c in
                    iter_read_points(args.file, blocks_per_chunk=16,
                                     scan_index=scan_index))
    N = int(total)
    n = N if args.limit is None else min(int(args.limit), N)
    out = args.out or (os.path.splitext(args.file)[0] + ".ply")
    written = 0
    if args.ascii:
        with atomic_output(out) as tmp:
            with open(tmp, "w") as f:
                f.write("ply\nformat ascii 1.0\n")
                f.write(f"element vertex {n}\n")
                f.write("property float x\nproperty float y\nproperty float z\n")
                f.write("property float intensity\n")
                f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
                f.write("end_header\n")
                for chunk in iter_read_points(args.file, blocks_per_chunk=16,
                                              scan_index=scan_index):
                    m = len(chunk["X"])
                    if written >= n:
                        break
                    take = min(m, n - written)
                    X = chunk["X"][:take]
                    Y = chunk["Y"][:take]
                    Z = chunk["Z"][:take]
                    I = chunk["I"][:take]
                    R = chunk["R"][:take]
                    G = chunk["G"][:take]
                    B = chunk["B"][:take]
                    for i in range(take):
                        f.write(f"{X[i]:.6f} {Y[i]:.6f} {Z[i]:.6f} "
                                f"{I[i]:.6f} {R[i]} {G[i]} {B[i]}\n")
                    written += take
    else:
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("intensity", "<f4"), ("red", "u1"),
                       ("green", "u1"), ("blue", "u1")])
        with atomic_output(out) as tmp:
            with open(tmp, "wb") as f:
                hdr = ("ply\nformat binary_little_endian 1.0\n"
                       f"element vertex {n}\n"
                       "property float x\nproperty float y\nproperty float z\n"
                       "property float intensity\n"
                       "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                       "end_header\n")
                f.write(hdr.encode("ascii"))
                for chunk in iter_read_points(args.file, blocks_per_chunk=16,
                                              scan_index=scan_index):
                    if written >= n:
                        break
                    take = min(len(chunk["X"]), n - written)
                    arr = np.empty(take, dtype=dt)
                    arr["x"] = chunk["X"][:take]
                    arr["y"] = chunk["Y"][:take]
                    arr["z"] = chunk["Z"][:take]
                    arr["intensity"] = chunk["I"][:take]
                    arr["red"] = chunk["R"][:take]
                    arr["green"] = chunk["G"][:take]
                    arr["blue"] = chunk["B"][:take]
                    arr.tofile(f)
                    written += take
    if written != n:
        raise SystemExit(f"ply: wrote {written} points, expected {n}")
    print(json.dumps({"command": "ply", "input": args.file, "output": out,
                      "points": int(n), "ascii": bool(args.ascii),
                      "scan_index": scan_index, "streamed": True,
                      "bytes": int(os.path.getsize(out))}, indent=2))
    return 0
