# Contributing

Thanks for considering a contribution to `blk360tool`!

## Development setup

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The offline test suite must pass without `raw/` or `target/` capture data. Tests
that need real captures live in `tests/test_integration_local.py` and are
skipped unless `BLK360TOOL_LOCAL_TESTS=1`.

## Guidelines

- Keep the project clean-room: do not add code, snippets, or fixtures copied
  from vendor SDKs or reverse-engineered vendor source. Format knowledge must
  come from observed capture bytes and be documented in
  `docs/development/NOTES.md` when significant.
- Never commit capture data (`raw/`, `target/`), generated E57s (`out/`), or
  personal data. Use synthetic fixtures built with `synthetic_points()` or
  small generated files.
- Add tests for bug fixes and new features. Run `pytest` before opening a pull
  request.
- Preserve existing CLI command names and public API symbols where possible;
  note intentional changes in `CHANGELOG.md`.
- Keep runtime dependencies minimal (NumPy + standard library; `ffmpeg` is an
  optional external tool for JPEG decoding).

## Reporting issues

Please include:

- `blk360tool --version` / Python version / OS
- the command or API call you ran
- the full error message
- for E57 issues, whether it reproduces on a synthetic file (never attach
  customer captures)
