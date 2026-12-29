# Benchmarks

Run `python scripts/benchmark_tool.py --raw-dir raw` to benchmark the current
machine. Typical verified operations and recent reference timings on this
development machine (Apple Silicon):

| Operation | Notes | Reference |
|---|---|---:|
| E57 page CRC-32C stamping | 150 MB file, vectorised NumPy | ~0.56 s |
| Batched ffmpeg JPEG decode | concat batches vs one-process-per-photo | 3 images 0.28 s vs 0.41 s; full local suite 86 s → 46 s |
| Target-like MLP full filter | scan 1771, 6.6M points, raw state | ~13 s |
| Sample E57 filter (`--preset range`) | 139 MB read/filter/write | ~2.9 s |
| Full `convert` demo scan | decode + clean + colour + gains + E57 | ~153–156 s |
| Streaming E57 write | bounded-memory block encoding | verified byte-identical to in-memory writer |
| Streaming multi-scan merge | 3 scans (multi-scan + single) block-by-block E57 | bounded memory, byte-correct output verified |
| Target-assisted calibration refinement | metadata start → 1 iteration, scan 1771 | ~10 s, range RMS ~5e-8 m |
| JPEG decode cache | repeated `decode_jpeg12`/`batch` on unchanged files | cache hit avoids ffmpeg; cleaned by `cache --clean` |
| Photometric profile fit | 2.5k–200k matched RGB points | sub-second affine/gamma fit |

The target-like filter accuracy on scan 1771: hole precision 0.823, recall
0.862, F1 0.842 (cell Jaccard 0.9939 vs target); held-out scan 3115 hole F1
0.748.
