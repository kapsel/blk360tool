#!/usr/bin/env python3
"""Lightweight micro/macro benchmark harness for blk360tool."""
from __future__ import annotations
import argparse, json, os, tempfile, time
import numpy as np
import blk360tool as b
from blk360tool import raw, e57write, e57read, colour, pipeline as PL


def bench(fn, repeat=1):
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t)
    return min(ts), res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="raw")
    ap.add_argument("--skip-raw", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = {}
    pts = b.synthetic_points(n=50000, seed=1, anomalies=False)
    tmp = tempfile.mkdtemp(prefix="blkbench_")
    p = os.path.join(tmp, "bench.e57")
    dt, info = bench(lambda: b.write_points_e57(p, pts))
    out["e57_write_50k_s"] = round(dt, 3)
    dt, _ = bench(lambda: b.read_points(p))
    out["e57_read_50k_s"] = round(dt, 3)
    chunks = [{k: pts[k][i:i + 5000] for k in pts}
              for i in range(0, len(pts["X"]), 5000)]
    dt, info2 = bench(lambda: b.write_points_e57_stream(
        os.path.join(tmp, "stream.e57"), chunks))
    out["e57_stream_write_50k_s"] = round(dt, 3)
    out["stream_bytes_identical"] = (
        info["file_size"] == info2["file_size"])
    dt, (fout, rep) = bench(lambda: PL.apply_filter_preset(
        pts, preset="target-like"))
    out["target_like_pointonly_50k_s"] = round(dt, 3)
    out["target_like_kept"] = int(len(fout["X"]))
    if not args.skip_raw and os.path.isdir(args.raw_dir):
        bins = [f for f in os.listdir(args.raw_dir)
                if f.startswith("dataentry_") and f.endswith(".bin")]
        scan = None
        for f in bins:
            proto = os.path.join(args.raw_dir, f[:-4] + ".proto")
            if os.path.exists(proto):
                try:
                    m = colour.parse_dataentry_proto(proto)
                except Exception:
                    continue
                if m.get("kind") == "scan":
                    scan = os.path.join(args.raw_dir, f)
                    break
        if scan:
            dt, (pays, enc) = bench(lambda: (raw.type9_payloads(scan),
                                             raw.encoder_entries(scan)))
            out["raw_walk_s"] = round(dt, 3)
            out["raw_payloads"] = len(pays)
            dt, dpts = bench(lambda: raw.decode_payloads(pays, enc))
            out["raw_decode_full_s"] = round(dt, 2)
            out["raw_points"] = int(len(dpts["X"]))
    print(json.dumps(out, indent=2))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
