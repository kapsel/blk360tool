#!/usr/bin/env python3
"""Quick raw-decode benchmark / accuracy check against a target E57.

Usage: PYTHONPATH=src python benchmarks/benchmark_raw.py [scan]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import blk360tool as b


def main(scan=1771, seq=24):
    bin_path = f"raw/dataentry_{scan}.bin"
    tgt_path = f"target/blk360_seq{seq:03d}_scan{scan}.e57"
    t0 = time.time()
    pays = b.type9_payloads(bin_path)
    enc = b.encoder_entries(bin_path)
    t1 = time.time()
    pts = b.decode_payloads(pays, enc)
    t2 = time.time()
    out = {
        "scan": scan, "payloads": len(pays), "points": int(len(pts["X"])),
        "load_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3),
    }
    if os.path.exists(tgt_path):
        tgt = b.read_points(tgt_path)
        pc = pts["row"] * 5400 + pts["col"]
        tc = tgt["row"] * 5400 + tgt["col"]
        u_p, st_p, _ = np.unique(pc, return_index=True, return_counts=True)
        u_t, st_t, _ = np.unique(tc, return_index=True, return_counts=True)
        common, ip, it = np.intersect1d(u_p, u_t, return_indices=True)
        pidx, tidx = st_p[ip], st_t[it]
        xyz = np.max(np.abs(np.stack([
            pts[k][pidx] - tgt[k][tidx] for k in ("X", "Y", "Z")])), axis=0)
        ie = np.abs(pts["I"][pidx] - tgt["I"][tidx])
        out.update({
            "target_points": int(len(tgt["X"])),
            "target_cells_missing": int(len(np.setdiff1d(u_t, u_p))),
            "extra_raw_cells": int(len(np.setdiff1d(u_p, u_t))),
            "matched_cells": int(len(common)),
            "xyz_max_m": float(xyz.max()) if len(xyz) else 0.0,
            "intensity_max": float(ie.max()) if len(ie) else 0.0,
            "total_s": round(time.time() - t0, 3),
        })
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1771)
