"""Minimal protobuf wire-format parser shared by raw side-file readers.

Returns top-level ``(field, wire, value)`` tuples; length-delimited values
stay as ``bytes``.  No schema or dependency is needed.
"""
from __future__ import annotations


def read_varint(b, i):
    v = 0
    shift = 0
    while True:
        if i >= len(b):
            raise ValueError("truncated varint")
        byte = b[i]
        i += 1
        v |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return v, i
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")


def parse_proto(data: bytes):
    """Parse top-level protobuf wire fields -> list of (field, wire, value)."""
    out = []
    i = 0
    n = len(data)
    while i < n:
        tag, i = read_varint(data, i)
        field, wire = tag >> 3, tag & 7
        if field == 0:
            raise ValueError("protobuf field 0")
        if wire == 0:
            v, i = read_varint(data, i)
            out.append((field, wire, v))
        elif wire == 1:
            if i + 8 > n:
                raise ValueError("truncated fixed64")
            out.append((field, wire, data[i:i + 8]))
            i += 8
        elif wire == 2:
            ln, i = read_varint(data, i)
            if i + ln > n:
                raise ValueError("truncated length-delimited field")
            out.append((field, wire, data[i:i + ln]))
            i += ln
        elif wire == 5:
            if i + 4 > n:
                raise ValueError("truncated fixed32")
            out.append((field, wire, data[i:i + 4]))
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
    return out
