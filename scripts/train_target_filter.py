#!/usr/bin/env python3
"""Reproducible target-like filter evaluation/training helper.

Example (requires scikit-learn for training):
  python scripts/train_target_filter.py evaluate --raw-dir raw --target-dir target \
      --seq 24 --scan 1771
  python scripts/train_target_filter.py train --raw-dir raw --target-dir target \
      --out custom_target_filter.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
import blk360tool as b
from blk360tool import raw, core, target_filter as TF


def _load_pair(raw_dir, target_dir, seq, scan):
    bp = os.path.join(raw_dir, f"dataentry_{scan}.bin")
    tp = os.path.join(target_dir, f"blk360_seq{seq:03d}_scan{scan}.e57")
    pays = raw.type9_payloads(bp)
    enc = raw.encoder_entries(bp)
    grid = raw.scan_grid(os.path.splitext(bp)[0] + ".proto")
    pts = raw.decode_payloads(pays, enc, r_grid=grid["rows"],
                              c_grid=grid["cols"], step=grid["step"])
    tgt = core.read_points(tp)
    return pts, tgt, pays, enc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--raw-dir", default="raw")
    ev.add_argument("--target-dir", default="target")
    ev.add_argument("--seq", type=int, required=True)
    ev.add_argument("--scan", type=int, required=True)
    ev.add_argument("--threshold", type=float, default=None)
    ev.add_argument("--out", default=None)
    tr = sub.add_parser("train")
    tr.add_argument("--raw-dir", default="raw")
    tr.add_argument("--target-dir", default="target")
    tr.add_argument("--pairs", default="24/1771,38/3115",
                    help="comma-separated seq/scan pairs")
    tr.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "evaluate":
        pts, tgt, pays, enc = _load_pair(args.raw_dir, args.target_dir,
                                         args.seq, args.scan)
        rf = TF.extract_raw_grid_features(pts, payloads=pays, encoder=enc)
        res = TF.evaluate_target_filter(
            pts, tgt, raw_grid_features=rf, threshold=args.threshold,
            payloads=pays, encoder=enc)
        txt = json.dumps(res, indent=2)
        if args.out:
            open(args.out, "w").write(txt + "\n")
        print(txt)
        return 0
    # train using optional scikit-learn
    chunks = []
    for pair in args.pairs.split(","):
        sq, sc = [int(x) for x in pair.strip().split("/")]
        pts, tgt, pays, enc = _load_pair(args.raw_dir, args.target_dir, sq, sc)
        # target_filter.train_target_filter_model accepts points/labels; use
        # target membership as labels
        from blk360tool import target_filter as TF2
        rf = TF2.extract_raw_grid_features(pts, payloads=pays, encoder=enc)
        chunks.append((pts, tgt, rf))
    # Delegate to the module helper when available (requires sklearn).
    pts0, tgt0, rf0 = chunks[0]
    model = TF.train_target_filter_model(
        pts0, target_points=tgt0, raw_grid_features=rf0)
    TF.save_target_filter_model(model, args.out)
    print(json.dumps({"saved": args.out, "pairs": len(chunks),
                      "threshold": model.get("threshold")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
