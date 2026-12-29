#!/usr/bin/env python3
"""Create a reproducible demo bundle (E57 + PLY + HTML + manifest).

Example:
  python scripts/make_demo.py --raw-dir raw --target-dir target --seq 24 --scan 1771       --out-dir out/demo_seq024
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
import blk360tool as b
from blk360tool import core, pipeline as PL, colour as acl
from blk360tool.image_io import atomic_output


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="raw")
    ap.add_argument("--target-dir", default="target")
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--scan", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-colour", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    base = f"blk360_seq{args.seq:03d}_scan{args.scan}"
    bin_path = os.path.join(args.raw_dir, f"dataentry_{args.scan}.bin")
    e57_path = os.path.join(args.out_dir, base + ".e57")
    colour = not args.no_colour
    rep = PL.convert_raw_to_e57(
        bin_path, e57_path, seq=args.seq, scan=args.scan,
        raw_dir=args.raw_dir, preset="clean", colour=colour,
        auto_neutral=True, solve_gains=True, calibration=None,
        metadata=True, scan_name=f"BLK360 seq {args.seq} scan {args.scan}",
    )
    pts = acl.read_e57_points(e57_path)
    viewer = os.path.join(args.out_dir, base + ".html")
    from blk360tool.pano_extras import write_pointcloud_html
    write_pointcloud_html(viewer, pts, max_points=50000)
    files = [e57_path, viewer]
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_bin": bin_path, "sequence": args.seq, "scan": args.scan,
        "points": int(len(pts["X"])),
        "files": [{"path": os.path.relpath(p, args.out_dir),
                   "bytes": os.path.getsize(p), "sha256": sha256(p)}
                  for p in files],
        "report": rep,
    }
    man_path = os.path.join(args.out_dir, "manifest.json")
    with atomic_output(man_path) as tmp:
        with open(tmp, "w") as f:
            json.dump(manifest, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    readme = os.path.join(args.out_dir, "README.md")
    with atomic_output(readme) as tmp:
        with open(tmp, "w") as f:
            f.write(
                f"# Demo export seq {args.seq:03d} scan {args.scan}\n\n"
                f"- `{base}.e57`: {len(pts['X']):,} points\n"
                f"- `{base}.html`: self-contained 3D viewer\n"
                f"- `manifest.json`: checksums/report\n")
    print(json.dumps({"out_dir": args.out_dir, "points": int(len(pts["X"])),
                      "files": files}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
