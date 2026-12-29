"""E57 reader for the BLK360 E57 layout.

Format facts (see docs/development/NOTES.md):
- Header: magic + 7 uint64 LE. hdr[2] = xml_offset; binary payload is
  bytes 64..xml_offset. hdr[3] = length of the cleaned XML document.
- Pagination: the file is split into 1024-byte pages; the last 4 bytes of
  each page are a big-endian CRC-32C checksum over the first 1020 bytes
  (page 0 includes the 64-byte header). The logical byte stream keeps bytes
  with (absolute_offset % 1024) < 1020. verify_page_checksums() validates
  the stored checksums.
- Payload: blocks at logical offset 16. Block header = 12 uint16 LE:
  [1, block_len, 9, len(f0), ..., len(f8)]. Next block at
  hoff + h[1] + 1.
- Fields 0-3: float32 LE (X, Y, Z, intensity). Fields 4-6: uint8
  (R, G, B). Field 7 (row): continuous LSB-first bitstream across
  blocks, width = ceil(log2(rowMaximum+1)). Field 8 (col): same,
  width = ceil(log2(colMaximum+1)).
"""
import math
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np


def read_header(path):
    with open(path, "rb") as f:
        hdr = f.read(64)
    if hdr[:8] != b"ASTM-E57":
        raise ValueError(f"not an E57 file: {path}")
    vals = struct.unpack_from("<7Q", hdr, 8)
    return vals  # [1, file_size, xml_offset, xml_size_cleaned, 1024, 1, last_field]


def verify_page_checksums(path, max_pages=None):
    """Validate the CRC-32C checksum at the end of every 1024-byte page.

    Target E57 files store a big-endian CRC-32C over the first 1020 bytes
    of each page (page 0 includes the 64-byte header).  pye57 ignores
    these bytes, but strict readers such as CloudCompare/libE57 reject a
    file whose checksums are zero or wrong.
    """
    from .e57write import crc32c_pages

    size = os.path.getsize(path)
    n_pages = (size + 1023) // 1024
    limit = n_pages if max_pages is None else min(n_pages, max_pages)
    mismatches = []
    # Read and verify many pages at once; crc32c_pages runs CRC-32C over all
    # pages in parallel with NumPy instead of a Python per-page/byte loop.
    pages_per_chunk = 16384
    with open(path, "rb") as f:
        p = 0
        while p < limit:
            want = min(pages_per_chunk, limit - p)
            data = f.read(want * 1024)
            full = len(data) // 1024
            if full:
                computed = crc32c_pages(data[:full * 1024])
                stored = np.frombuffer(
                    data[:full * 1024], dtype=">u4"
                ).reshape(full, 256)[:, 255]
                bad = np.flatnonzero(stored != computed)
                for idx in bad[:10 - len(mismatches)]:
                    i = int(idx)
                    mismatches.append((p + i, int(stored[i]),
                                       int(computed[i]), "mismatch"))
                p += full
            if len(data) < want * 1024:
                if len(data) % 1024:
                    mismatches.append((p, None, None, "short page"))
                break
    return {
        "pages": n_pages,
        "checked_pages": limit,
        "ok": len(mismatches) == 0 and size % 1024 == 0,
        "size_aligned_1024": size % 1024 == 0,
        "mismatch_count": len(mismatches),
        "first_mismatches": mismatches[:10],
    }


def _clean_mask(n_bytes, start_offset):
    idx = np.arange(start_offset, start_offset + n_bytes, dtype=np.int64)
    return (idx % 1024) < 1020


def clean_payload(path):
    """Return cleaned binary payload (numpy uint8 array)."""
    vals = read_header(path)
    xml_off = vals[2]
    with open(path, "rb") as f:
        f.seek(64)
        raw = f.read(xml_off - 64)
    return np.frombuffer(raw, dtype=np.uint8)[_clean_mask(len(raw), 64)]


def clean_xml(path):
    """Return the cleaned XML document as bytes (parseable)."""
    vals = read_header(path)
    xml_off = vals[2]
    with open(path, "rb") as f:
        f.seek(xml_off)
        raw = f.read()
    cleaned = np.frombuffer(raw, dtype=np.uint8)[_clean_mask(len(raw), xml_off)]
    return cleaned[: vals[3]].tobytes()


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def parse_xml(path):
    """Parse the cleaned XML; return (root, info dict)."""
    root = ET.fromstring(clean_xml(path))
    info = {}
    for el in root.iter():
        name = _local(el.tag)
        text = (el.text or "").strip()
        if name == "points" and "recordCount" in el.attrib:
            info.setdefault("recordCount", int(el.attrib["recordCount"]))
        elif name == "rowMaximum" and text:
            info.setdefault("rowMaximum", int(text))
        elif name == "columnMaximum" and text:
            info.setdefault("columnMaximum", int(text))
    info.setdefault("rowMaximum", 0)
    info.setdefault("columnMaximum", 0)
    return root, info


def _bitstream_values(byte_chunks, width, count):
    """Decode `count` LSB-first `width`-bit values from concatenated chunks."""
    if int(width) <= 0:
        return np.zeros(int(count), dtype=np.int64)
    bits = np.unpackbits(np.concatenate(byte_chunks), bitorder="little")
    n = count * width
    bits = bits[:n].reshape(count, width)
    vals = np.zeros(count, dtype=np.int64)
    for j in range(width):
        vals |= bits[:, j].astype(np.int64) << j
    return vals


def _section_table(path):
    """Return per-scan metadata plus raw section ranges."""
    root, info = parse_xml(path)
    vals = read_header(path)
    xml_off = int(vals[2])
    sections = []
    data3d = None
    for el in root.iter():
        if _local(el.tag) == "data3D":
            data3d = el
            break
    if data3d is None:
        return []
    for idx, vc in enumerate(c for c in data3d if _local(c.tag) == "vectorChild"):
        name = None
        points_el = None
        row_max = col_max = None
        for ch in vc.iter():
            nm = _local(ch.tag)
            txt = (ch.text or "").strip()
            if nm == "name" and name is None:
                name = txt
            elif nm == "points" and points_el is None:
                points_el = ch
            elif nm == "rowMaximum" and row_max is None and txt:
                try:
                    row_max = int(txt)
                except ValueError:
                    pass
            elif nm == "columnMaximum" and col_max is None and txt:
                try:
                    col_max = int(txt)
                except ValueError:
                    pass
        record_count = None
        file_offset = None
        if points_el is not None:
            if "recordCount" in points_el.attrib:
                try:
                    record_count = int(points_el.attrib["recordCount"])
                except ValueError:
                    pass
            if "fileOffset" in points_el.attrib:
                try:
                    file_offset = int(points_el.attrib["fileOffset"])
                except ValueError:
                    pass
        sections.append({
            "index": idx, "name": name, "record_count": record_count,
            "row_max": row_max, "col_max": col_max,
            "file_offset": file_offset, "xml_offset": xml_off,
        })
    # Resolve raw section headers: [type=1, section_len, data_offset, 0].
    for i, sc in enumerate(sections):
        fo = sc.get("file_offset")
        next_off = (sections[i + 1].get("file_offset")
                    if i + 1 < len(sections) else xml_off)
        if fo is None:
            fo = 48
        try:
            with open(path, "rb") as f:
                f.seek(fo)
                hdr = f.read(32)
            if len(hdr) == 32:
                q = struct.unpack("<4Q", hdr)
                if q[0] == 1 and 32 <= q[2] <= (next_off or xml_off):
                    sc["section_len"] = int(q[1])
                    sc["data_offset"] = int(q[2])
                    sc["end_offset"] = int(next_off or sc["xml_offset"])
                else:
                    sc["data_offset"] = 80
                    sc["end_offset"] = int(next_off or sc["xml_offset"])
            else:
                sc["data_offset"] = 80
                sc["end_offset"] = int(next_off or sc["xml_offset"])
        except OSError:
            sc["data_offset"] = 80
            sc["end_offset"] = int(next_off or sc["xml_offset"])
    return sections


def list_scans(path):
    """List data3D scan entries (metadata + section offsets) in an E57."""
    out = []
    for sc in _section_table(path):
        out.append({k: sc.get(k) for k in
                    ("index", "name", "record_count", "row_max", "col_max",
                     "file_offset", "data_offset", "end_offset")})
    return out

def read_points(path, max_blocks=None, scan_index=0):
    """Read points from an E57 file.

    Returns dict of numpy arrays: X, Y, Z, I (float32), R, G, B (uint8),
    row, col (int64). Raises if counts don't match recordCount.  For
    multi-scan E57 files ``scan_index`` selects the scan when the file has
    multiple contiguous vector sections; single-scan files use index 0.
    """
    scans = list_scans(path)
    if scan_index < 0 or (scans and scan_index >= len(scans)):
        raise IndexError(f"scan_index {scan_index} out of range "
                         f"({len(scans)} scans)")
    if scan_index != 0 or len(scans) > 1:
        chunks = list(iter_read_points(path, blocks_per_chunk=1,
                                       scan_index=scan_index))
        if not chunks:
            return {"X": np.zeros(0, np.float32), "Y": np.zeros(0, np.float32),
                    "Z": np.zeros(0, np.float32), "I": np.zeros(0, np.float32),
                    "R": np.zeros(0, np.uint8), "G": np.zeros(0, np.uint8),
                    "B": np.zeros(0, np.uint8), "row": np.zeros(0, np.int64),
                    "col": np.zeros(0, np.int64)}
        return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    _, info = parse_xml(path)
    width_row = math.ceil(math.log2(info["rowMaximum"] + 1))
    width_col = math.ceil(math.log2(info["columnMaximum"] + 1))
    payload = clean_payload(path)

    f0, f1, f2, f3 = [], [], [], []
    rgb = [[], [], []]
    row_chunks, col_chunks = [], []
    nblocks = 0
    hoff = 16
    while hoff + 24 <= len(payload):
        h = struct.unpack_from("<12H", payload, hoff)
        if h[0] != 1 or h[2] != 9:
            raise ValueError(f"bad block header at {hoff}: {h}")
        p = hoff + 24
        fields = []
        for ln in h[3:]:
            fields.append(payload[p:p + ln])
            p += ln
        f0.append(np.frombuffer(fields[0].tobytes(), dtype="<f4"))
        f1.append(np.frombuffer(fields[1].tobytes(), dtype="<f4"))
        f2.append(np.frombuffer(fields[2].tobytes(), dtype="<f4"))
        f3.append(np.frombuffer(fields[3].tobytes(), dtype="<f4"))
        for i in range(3):
            rgb[i].append(fields[4 + i].copy())
        row_chunks.append(fields[7])
        col_chunks.append(fields[8])
        hoff = hoff + h[1] + 1
        nblocks += 1
        if max_blocks and nblocks >= max_blocks:
            break

    X = np.concatenate(f0)
    Y = np.concatenate(f1)
    Z = np.concatenate(f2)
    I = np.concatenate(f3)
    R = np.concatenate(rgb[0])
    G = np.concatenate(rgb[1])
    B = np.concatenate(rgb[2])
    n = len(X)
    if not max_blocks and n != info["recordCount"]:
        raise ValueError(f"point count {n} != recordCount {info['recordCount']}")
    row = _bitstream_values(row_chunks, width_row, n)
    col = _bitstream_values(col_chunks, width_col, n)
    return {
        "X": X, "Y": Y, "Z": Z, "I": I,
        "R": R, "G": G, "B": B,
        "row": row, "col": col,
    }


class _LogicalReader:
    """Read E57 cleaned logical bytes from a raw page-layout file range."""

    def __init__(self, path, start_offset, end_offset):
        self.f = open(path, "rb")
        self.raw_pos = int(start_offset)
        self.end = int(end_offset)
        self.buf = bytearray()
        self.logical_pos = 0

    def close(self):
        self.f.close()

    def _fill(self, n):
        while len(self.buf) < n and self.raw_pos < self.end:
            page_base = (self.raw_pos // 1024) * 1024
            page_data_end = page_base + 1020
            pos = self.raw_pos
            if pos % 1024 >= 1020:
                self.raw_pos = page_base + 1024
                continue
            take_end = min(page_data_end, self.end)
            take = take_end - pos
            if take <= 0:
                self.raw_pos = page_base + 1024
                continue
            self.f.seek(pos)
            data = self.f.read(take)
            if not data:
                self.raw_pos = self.end
                break
            self.buf.extend(data)
            self.raw_pos = pos + len(data)
            if self.raw_pos >= page_data_end:
                self.raw_pos = page_base + 1024

    def read(self, n):
        n = int(n)
        if n <= 0:
            return b""
        self._fill(n)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        self.logical_pos += len(out)
        return out


class _BitstreamDecoder:
    """Incremental LSB-first bitstream decoder across E57 payload blocks."""

    def __init__(self, width):
        self.width = int(width)
        self.buf = bytearray()
        self.bitpos = 0

    def append(self, data):
        self.buf.extend(data)

    def available_bits(self):
        return len(self.buf) * 8 - self.bitpos

    def read_values(self, count):
        count = int(count)
        if count <= 0:
            return np.zeros(0, dtype=np.int64)
        if self.width <= 0:
            return np.zeros(count, dtype=np.int64)
        need_bits = count * self.width
        start_bit = self.bitpos
        end_bit = start_bit + need_bits
        need_bytes = (end_bit + 7) // 8
        if len(self.buf) < need_bytes:
            raise ValueError("truncated row/column bitstream")
        raw = np.frombuffer(bytes(self.buf[:need_bytes]), dtype=np.uint8)
        bits = np.unpackbits(raw, bitorder="little")[start_bit:end_bit]
        bits = bits.reshape(count, self.width)
        vals = np.zeros(count, dtype=np.int64)
        for j in range(self.width):
            vals |= bits[:, j].astype(np.int64) << j
        self.bitpos = end_bit
        drop_bytes = start_bit // 8
        if drop_bytes > 0:
            del self.buf[:drop_bytes]
            self.bitpos -= drop_bytes * 8
        return vals


def sample_points(path, max_points=8000, *, seed=0, scan_index=0,
                  blocks_per_chunk=16):
    """Stream an E57 scan and return a deterministic random point subset.

    Only the sampled arrays are held in memory.  The sample is drawn from the
    full ``recordCount`` (when present) so it is uniform across the scan and
    independent of block boundaries.  Returns a canonical point dict.
    """
    scans = _section_table(path)
    if not scans:
        raise ValueError("E57 has no data3D scans")
    if scan_index < 0 or scan_index >= len(scans):
        raise IndexError(f"scan_index {scan_index} out of range ({len(scans)} scans)")
    scan = scans[int(scan_index)]
    rc = scan.get("record_count")
    rng = np.random.default_rng(int(seed))
    if rc is not None:
        rc = int(rc)
        k = min(int(max_points), rc)
        if k >= rc:
            return read_points(path, scan_index=scan_index)
        chosen = np.sort(rng.choice(rc, k, replace=False))
    else:
        chosen = None
    parts = []
    offset = 0
    for chunk in iter_read_points(path, blocks_per_chunk=blocks_per_chunk,
                                  scan_index=scan_index):
        m = len(chunk["X"])
        if chosen is not None:
            lo = int(np.searchsorted(chosen, offset, side="left"))
            hi = int(np.searchsorted(chosen, offset + m, side="left"))
            if hi > lo:
                idx = chosen[lo:hi] - offset
                parts.append({k: np.asarray(v)[idx] for k, v in chunk.items()})
        else:
            parts.append(chunk)
        offset += m
    if not parts:
        return {"X": np.zeros(0, np.float32), "Y": np.zeros(0, np.float32),
                "Z": np.zeros(0, np.float32), "I": np.zeros(0, np.float32),
                "R": np.zeros(0, np.uint8), "G": np.zeros(0, np.uint8),
                "B": np.zeros(0, np.uint8), "row": np.zeros(0, np.int64),
                "col": np.zeros(0, np.int64)}
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if chosen is None and len(out["X"]) > int(max_points):
        idx = np.sort(rng.choice(len(out["X"]), int(max_points), replace=False))
        out = {k: v[idx] for k, v in out.items()}
    return out


def iter_read_points(path, *, blocks_per_chunk=16, max_blocks=None,
                     scan_index=0):
    """Yield point-cloud chunks from an E57 scan (streaming, bounded memory).

    Supports multi-scan E57 files via ``scan_index``.  Each yielded dict has
    the same keys/dtypes as :func:`read_points`.
    """
    from collections import deque

    scans = _section_table(path)
    if not scans:
        raise ValueError("E57 has no data3D scans")
    if scan_index < 0 or scan_index >= len(scans):
        raise IndexError(f"scan_index {scan_index} out of range "
                         f"({len(scans)} scans)")
    scan = scans[int(scan_index)]
    width_row = max(0, math.ceil(math.log2(int(scan["row_max"] or 0) + 1)))
    width_col = max(0, math.ceil(math.log2(int(scan["col_max"] or 0) + 1)))
    start_off = int(scan.get("data_offset", 80))
    end_off = int(scan.get("end_offset", scan.get("xml_offset")))
    record_count = scan.get("record_count")
    reader = _LogicalReader(path, start_off, end_off)
    row_stream = _BitstreamDecoder(width_row)
    col_stream = _BitstreamDecoder(width_col)
    blocks_per_chunk = max(1, int(blocks_per_chunk))
    queue = deque()
    nblocks_read = 0
    total_points = 0
    eof = False

    def read_one_block():
        nonlocal nblocks_read, eof
        hdr = reader.read(24)
        if len(hdr) == 0:
            eof = True
            return None
        if len(hdr) < 24:
            raise ValueError(f"truncated E57 block header at block {nblocks_read}")
        h = struct.unpack("<12H", hdr)
        if h[0] != 1 or h[2] != 9:
            raise ValueError(f"bad block header at block {nblocks_read}: {h}")
        total_len = int(h[1]) + 1
        rest = reader.read(total_len - 24)
        if len(rest) < total_len - 24:
            raise ValueError(f"truncated E57 block body at block {nblocks_read}")
        p = 0
        fields = []
        for ln in h[3:]:
            fields.append(rest[p:p + ln])
            p += ln
        block = {
            "X": np.frombuffer(fields[0], dtype="<f4").copy(),
            "Y": np.frombuffer(fields[1], dtype="<f4").copy(),
            "Z": np.frombuffer(fields[2], dtype="<f4").copy(),
            "I": np.frombuffer(fields[3], dtype="<f4").copy(),
            "R": np.frombuffer(fields[4], dtype=np.uint8).copy(),
            "G": np.frombuffer(fields[5], dtype=np.uint8).copy(),
            "B": np.frombuffer(fields[6], dtype=np.uint8).copy(),
        }
        row_stream.append(fields[7])
        col_stream.append(fields[8])
        nblocks_read += 1
        return block

    def enough(blocks):
        want = sum(len(b["X"]) for b in blocks)
        return (width_row <= 0 or row_stream.available_bits() >= want * width_row)            and (width_col <= 0 or col_stream.available_bits() >= want * width_col)

    try:
        while True:
            if max_blocks is not None and nblocks_read >= max_blocks and not queue:
                break
            while not eof and len(queue) < blocks_per_chunk and                     (max_blocks is None or nblocks_read < max_blocks):
                b = read_one_block()
                if b is None:
                    break
                queue.append(b)
                if record_count is not None and                         sum(len(q["X"]) for q in queue) >= record_count:
                    break
            if not queue:
                break
            take = min(blocks_per_chunk, len(queue))
            if record_count is not None:
                acc = 0
                take = 0
                for b in queue:
                    if acc >= record_count:
                        break
                    acc += len(b["X"])
                    take += 1
                take = max(1, take)
            blocks = [queue.popleft() for _ in range(take)]
            while not enough(blocks) and not eof:
                b = read_one_block()
                if b is None:
                    break
                # extra block belongs to next chunk; keep it in queue, but its
                # bitstream bytes are appended already.
                queue.append(b)
            n = sum(len(b["X"]) for b in blocks)
            row = row_stream.read_values(n)
            col = col_stream.read_values(n)
            total_points += n
            out = {}
            for k in ("X", "Y", "Z", "I", "R", "G", "B"):
                out[k] = np.concatenate([b[k] for b in blocks])
            out["row"] = row
            out["col"] = col
            yield out
            if max_blocks is not None and nblocks_read >= max_blocks and not queue:
                break
            if record_count is not None and total_points >= record_count:
                break
    finally:
        reader.close()
    if max_blocks is None and record_count is not None and total_points != record_count:
        raise ValueError(
            f"point count {total_points} != recordCount {record_count}")

def read_points_stream(path, *, blocks_per_chunk=16, scan_index=0):
    """Concatenate :func:`iter_read_points` into one point dict."""
    chunks = list(iter_read_points(path, blocks_per_chunk=blocks_per_chunk,
                                   scan_index=scan_index))
    if not chunks:
        return {"X": np.zeros(0, np.float32), "Y": np.zeros(0, np.float32),
                "Z": np.zeros(0, np.float32), "I": np.zeros(0, np.float32),
                "R": np.zeros(0, np.uint8), "G": np.zeros(0, np.uint8),
                "B": np.zeros(0, np.uint8), "row": np.zeros(0, np.int64),
                "col": np.zeros(0, np.int64)}
    return {k: np.concatenate([c[k] for c in chunks])
            for k in chunks[0]}


if __name__ == "__main__":
    import sys

    path = sys.argv[1]
    print("header:", read_header(path))
    _, info = parse_xml(path)
    print("info:", info)
    pts = read_points(path)
    print("points:", {k: (v.shape, v.dtype) for k, v in pts.items()})
    print("row range:", pts["row"].min(), pts["row"].max(), " col range:",
          pts["col"].min(), pts["col"].max())
    print("first point:", {k: pts[k][0] for k in pts})
    print("last point:", {k: pts[k][-1] for k in pts})
