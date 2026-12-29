import math
import struct

import numpy as np
import pytest

import blk360tool as b
from blk360tool import raw as rawmod


def _record(rec_type: int, payload: bytes) -> bytes:
    # Minimal container framing: [type][3 header bytes][u32 length][payload].
    return bytes([rec_type, 8, 1, 2]) + struct.pack("<I", len(payload)) + payload


def test_walk_type9_and_encoder_entries(tmp_path):
    p1 = b"\x11" * 20
    p2 = b"\x22" * 30
    enc = struct.pack("<fII", 1.25, 0x12345678, 2)
    blob = (
        _record(6, b"hdr6")
        + _record(2, enc)
        + _record(9, p1)
        + _record(9, p2)
    )
    path = tmp_path / "fake.bin"
    path.write_bytes(blob)

    data, recs = b.walk(str(path))
    assert data == blob
    assert [r[1] for r in recs] == [6, 2, 9, 9]
    assert b.type9_payloads(str(path)) == [p1, p2]

    angles, counters, channels, rec_idx = b.encoder_entries(str(path))
    assert angles.tolist() == [np.float32(1.25)]
    assert counters.tolist() == [0x12345678]
    assert channels.tolist() == [2]
    assert rec_idx.tolist() == [1]


def test_token_framing_includes_six_byte_tokens():
    assert rawmod.token_length(0x01) == 2
    assert rawmod.token_length(0x02) == 3
    assert rawmod.token_length(0x04) == 4
    assert rawmod.token_length(0x10) == 5
    assert rawmod.token_length(0x00) == 6

    hdr = b"\x00" * 17
    body = (
        b"\x01\x00"              # L2, V=1
        + b"\x02\x00\x00"        # L3, V=2
        + b"\x04\x00\x00\x00"    # L4, V=4
        + b"\x10\x00\x00\x00\x00"  # L5, V=0x10
        + b"\x00\x00\x00\x00\x00\x00"  # L6, V=0
    )
    h, L, V = rawmod.tokenize_payload(hdr + body)
    assert h == hdr
    assert L.tolist() == [2, 3, 4, 5, 6]
    assert V.tolist() == [1, 2, 4, 0x10, 0]

    with pytest.raises(ValueError):
        rawmod.tokenize_payload(hdr + b"\x04\x00")  # truncated L4


def _synthetic_payload():
    T0 = 500
    base = 615
    full40 = T0 * 16
    X = (T0 + base) & 0xFFF
    U = 100000
    S = 30
    state = (U << 8) | S
    H = (state & ((1 << 27) - 1))            # V0
    H |= (0 & 3) << 37                       # mode_init
    H |= 1 << 39
    H |= (state & ((1 << 27) - 1)) << 41     # W
    H |= X << 68
    hdr = (full40.to_bytes(5, "little")
           + b"\x00"
           + bytes([0x10])
           + H.to_bytes(10, "little"))
    assert len(hdr) == 17
    # One L2 token with zero deltas keeps the valid header state.
    return hdr + b"\x01\x00"


def test_decode_payloads_contract():
    payload = _synthetic_payload()
    c0 = rawmod.BETA_C0
    enc = {
        "a2": np.array([c0, c0]),
        "c2": np.array([0.0, 2000.0]),
        "a2u": np.array([c0, c0]),
        "a4": np.array([1.2, 1.2]),
        "c4": np.array([0.0, 2000.0]),
        "a4u": np.array([1.2, 1.2]),
    }
    pts = b.decode_payloads([payload], enc)
    assert set(pts) == {"X", "Y", "Z", "I", "R", "G", "B", "row", "col"}
    assert len(pts["X"]) == 3  # header V0, header W, body token
    assert pts["X"].dtype == np.float32
    assert pts["row"].dtype == np.int64
    assert pts["R"].dtype == np.uint8
    assert np.all(pts["R"] == 0) and np.all(pts["G"] == 0) and np.all(pts["B"] == 0)
    order = pts["row"] * 5400 + pts["col"]
    assert np.all(np.diff(order) >= 0)
    rng = np.sqrt(pts["X"].astype(float) ** 2
                  + pts["Y"].astype(float) ** 2
                  + pts["Z"].astype(float) ** 2)
    assert np.all(rng > 0.6)

    # Optional standalone-point cleanup is off by default and usable as option.
    cleaned = b.decode_payloads([payload], enc, drop_isolated=True)
    assert len(cleaned["X"]) == 0


def test_decode_from_raw_synthetic_container(tmp_path):
    c0 = rawmod.BETA_C0
    enc2 = struct.pack("<fII", c0, 0, 0) + struct.pack("<fII", c0, 2000, 0)
    enc4a = struct.pack("<fII", 1.2, 0, 0)
    enc4b = struct.pack("<fII", 1.2, 2000, 0)
    blob = (
        _record(2, enc2)
        + _record(4, enc4a)
        + _record(4, enc4b)
        + _record(9, _synthetic_payload())
    )
    path = tmp_path / "fake.bin"
    path.write_bytes(blob)
    pts = b.decode_from_raw(str(path))
    assert set(pts) >= {"X", "Y", "Z", "I", "R", "G", "B", "row", "col"}
    assert len(pts["X"]) == 3


def test_streaming_and_worker_decode_equivalent():
    payload = _synthetic_payload()
    c0 = rawmod.BETA_C0
    enc = {
        "a2": np.array([c0, c0]),
        "c2": np.array([0.0, 2000.0]),
        "a2u": np.array([c0, c0]),
        "a4": np.array([1.2, 1.2]),
        "c4": np.array([0.0, 2000.0]),
        "a4u": np.array([1.2, 1.2]),
    }
    payloads = [payload, payload, payload]
    base = b.decode_payloads(payloads, enc)
    par = b.decode_payloads(payloads, enc, workers=2)
    for k in base:
        assert np.array_equal(base[k], par[k]), k
    chunks = list(b.iter_decode_payload_chunks(payloads, enc, chunk_payloads=1))
    assert len(chunks) == 3
    for k in base:
        assert np.array_equal(base[k], np.concatenate([c[k] for c in chunks])), k
