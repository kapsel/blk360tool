# Target-side point filter note

Investigation date: 2026-12-22

The raw type-9 decoder reproduces the target E57 geometry, intensity, and
row/col cells for every point that is present in the target.  It also predicts
a further **122,961 grid cells** in scan 1771 (`seq024`) that pass the raw
range/intensity/FOV/cell rule but are absent from the target E57.  Those cells
account for **123,150 missing target points** (1.90% of the target cloud) and
189 of the 9,025 target duplicate cells.

Observation from the target E57: the missing cells are not scattered randomly
and are not explained by any spare raw token bit, header field, state
variable, metadata field, or encoder value.  They are concentrated on local
depth/intensity discontinuities (flying/edge/mixed-return pixels), boundaries
of raw validity gaps, and rough surface patches.  In a strictly smooth
interior region only 1 of 464,373 candidate cells is absent.

This means the target E57 has been passed through an additional
target-side/export-side point filter (or equivalent quality/edge-noise
rejection), and that filter must be reconstructed separately if exact target
point counts/order (and E57 replay) are required.  The raw-only decoder remains
the complete raw reconstruction: 100% target-cell recall, exact XYZ/intensity
on all 6.47M matched cells, and these 122,961 extra cells as the sole
validity-mask discrepancy for scan 1771.

Work in progress: identify an identical deterministic filter rule from the
target E57 point set and/or the raw scan grid.

## Follow-up findings (2026-12-22)

No standard target-side filter reproduces the hole mask exactly. Tested 3D
SOR/ROR/voxel/curvature/plane filters, 2D scan-grid range/intensity edge and
morphology filters, flying-pixel/min-max rules, connected components and
temporal/duplicate rules; best balanced F1 was ~0.59. A legitimate-feature
HistGradientBoosting surrogate reaches held-out-row AUC ~0.999, AP ~0.94,
F1 ~0.88, so the mask is strongly predicted by raw-grid neighbourhood
statistics. A particularly strong signal is invalid-state pockets: 30,920
candidate cells have >=2 raw-neighbour cells with S=255, and 30,917 of those
are holes. `pipeline.apply_target_like_filter()` is available as an optional
approximate heuristic preset; the standard decoder keeps the exact raw
validity rule.

## Implemented surrogate (2026-12-22 follow-up)

`pipeline.apply_target_like_filter()` now uses a pure-NumPy surrogate built
from the neighbourhood observations above:

* remove candidate cells with a 3x3 range spread > 0.15 m or intensity spread
  > 0.5 (normalised),
* remove cells with fewer than 2/9 valid grid neighbours (gap-edge rule),
* when raw decoding supplies the optional invalid-state mask (cells where the
  decoded state `S == 255`), remove cells with >= 2 invalid-state neighbours.

On scan 1771 (6,599,416 raw-valid points, 6,467,241 target unique cells,
122,961 raw-only cells):

| variant | TP | FP | FN | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| grid features only | 76,259 | 64,218 | 46,702 | 0.543 | 0.620 | 0.579 |
| + S=255 neighbour mask | 102,078 | 64,253 | 20,883 | 0.614 | 0.830 | 0.705 |

The S=255 neighbour rule alone predicts 31,055 holes with 37 false positives
(~99.9% precision). `raw.decode_payloads(collect_invalid_state=True)` exposes
the sparse invalid-state cells as `s255_row`/`s255_col`; `convert
--preset target-like` forwards them to the surrogate. This is still an
optional approximate filter, not an exact replay of the export-side rule.

## Bundled MLP surrogate (`target_filter.py`)

The optional preset now uses a compact NumPy-only MLP surrogate
(`src/blk360tool/target_filter.py`, weights in `_target_filter_model.npz`
with an embedded base64 copy in `_target_filter_model_data.py`).  The `full`
model consumes 90 local-grid range/intensity/3-D features plus raw type-9
state-grid features (especially `S == 255` pocket neighbourhood counts); the
`pointonly` fallback uses only decoded point-cloud features.

Held-out `scan3115` (8,572,728 candidate cells, 242,743 holes), `full` model
at threshold 0.93: AUC 0.9937, AP 0.8484, precision 0.719, recall 0.778,
F1 0.7475.  `scan1771` (training set), same threshold: AUC 0.9983, AP 0.9286,
precision 0.823, recall 0.862, F1 0.8418; output count 6,470,395 vs target
6,476,266 points.  Point-only fallback on scan1771: F1 0.7427.  Inference
takes ~7-13 s for a 6.6-8.6M point scan in pure NumPy.  This remains an
approximate surrogate; exact replay requires the undisclosed target mask.
