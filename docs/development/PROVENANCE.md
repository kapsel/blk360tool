# Provenance and clean-room policy

`blk360tool` is developed as a clean-room, black-box implementation using only:

- bytes in the local `raw/` capture side files and E57 payloads in `target/`
- public standards (ASTM E2807 / E57, protobuf wire format, PNG/JPEG, CRC-32C)
- generic libraries (NumPy, stdlib, optional imagecodecs / ffmpeg)

Constants, calibration models, filter features and tests are derived from
those inputs. No source code, generated bindings, decoded shader code or
vendor SDK/firmware material from Leica or other projects is copied into this
repository. Any future SDK-derived functionality requires a fresh clean-room
specification/implementation process and must not reuse this repository's
reverse-engineered material.

The bundled target-like MLP model (`target_filter.py`,
`_target_filter_model_data.py`) is trained on raw/target cell labels and uses
only the feature formulas in that module at inference time; model metadata
and thresholds are recorded in reports. Raw/target data itself is never
committed (see `.gitignore`).

Third-party dependencies are generic open-source libraries; retain their
licence notices in distributions (notably ffmpeg, or imagecodecs and the
libjpeg-turbo it bundles, if distributed).
