"""E57 writer for the BLK360 E57 layout.

Format facts (see docs/development/NOTES.md):
- Header: magic + 7 uint64 LE: [1, file_size, xml_offset, xml_size_cleaned,
  1024, 1, last_field]. Payload is bytes 64..xml_offset.
- Pagination: the file is divided into 1024-byte pages. The last 4 bytes of
  every page hold a big-endian CRC-32C checksum over the page's first 1020
  bytes (page 0 includes the header). The logical byte stream is the
  concatenation of each page's first 1020 bytes; helpers below place logical
  bytes into that paged layout and stamp the checksums.
  hdr[3] = length of the cleaned XML; hdr[6] = cleaned payload length + 16.
- Payload blocks: header = 12 uint16 LE [1, block_len, 9, len(f0)..len(f8)]
  at logical offset 16; next block at hoff + h[1] + 1. Blocks hold
  2250 points. Fields 0-3: float32 LE (X, Y, Z, intensity); 4-6: uint8
  (R, G, B); 7: row bitstream LSB-first, width ceil(log2(rowMax+1));
  8: col bitstream LSB-first, width ceil(log2(colMax+1)). Bitstreams are
  continuous across blocks (last value of a block may be truncated at
  the byte boundary; its remaining bits start the next block's field).
- XML: logical XML document (first hdr[3] bytes after xml_offset).

This module writes points (X, Y, Z, I, R, G, B, row, col) into that
format. An optional XML template can be supplied (for example from an
existing E57 file); otherwise a minimal built-in E57 XML document is used.
recordCount, rowMaximum/columnMaximum and cartesianBounds are updated.
"""
import math
import struct

import numpy as np

from .tools import atomic_output

BLOCK_POINTS = 2250

# Minimal standards-shaped E57 XML used when no external template is supplied.
_DEFAULT_XML_TEMPLATE = b'''<?xml version="1.0" encoding="UTF-8"?>
<e57Root type="Structure" xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0">
  <formatName type="String"><![CDATA[ASTM E57 3D Imaging Data File]]></formatName>
  <guid type="String"><![CDATA[00000000-0000-0000-0000-000000000000]]></guid>
  <versionMajor type="Integer">1</versionMajor>
  <versionMinor type="Integer">0</versionMinor>
  <e57LibraryVersion type="String"><![CDATA[blk360tool]]></e57LibraryVersion>
  <data3D type="Vector" allowHeterogeneousChildren="1">
    <vectorChild type="Structure">
      <guid type="String"><![CDATA[00000000-0000-0000-0000-000000000001]]></guid>
      <name type="String"><![CDATA[scan]]></name>
      <points type="CompressedVector" fileOffset="48" recordCount="0">
        <prototype type="Structure">
          <cartesianX type="Float" precision="single" minimum="0" maximum="0">0</cartesianX>
          <cartesianY type="Float" precision="single" minimum="0" maximum="0">0</cartesianY>
          <cartesianZ type="Float" precision="single" minimum="0" maximum="0">0</cartesianZ>
          <intensity type="Float" precision="single" minimum="0" maximum="0">0</intensity>
          <colorRed type="Integer" minimum="0" maximum="255"/>
          <colorGreen type="Integer" minimum="0" maximum="255"/>
          <colorBlue type="Integer" minimum="0" maximum="255"/>
          <rowIndex type="Integer" minimum="0" maximum="0">0</rowIndex>
          <columnIndex type="Integer" minimum="0" maximum="0">0</columnIndex>
        </prototype>
        <codecs type="Vector" allowHeterogeneousChildren="1">
        </codecs>
      </points>
      <cartesianBounds type="Structure">
        <xMinimum type="Float">0</xMinimum>
        <xMaximum type="Float">0</xMaximum>
        <yMinimum type="Float">0</yMinimum>
        <yMaximum type="Float">0</yMaximum>
        <zMinimum type="Float">0</zMinimum>
        <zMaximum type="Float">0</zMaximum>
      </cartesianBounds>
      <indexBounds type="Structure">
        <rowMinimum type="Integer">0</rowMinimum>
        <rowMaximum type="Integer">0</rowMaximum>
        <columnMinimum type="Integer">0</columnMinimum>
        <columnMaximum type="Integer">0</columnMaximum>
        <returnMinimum type="Integer">0</returnMinimum>
        <returnMaximum type="Integer">0</returnMaximum>
      </indexBounds>
      <intensityLimits type="Structure">
        <intensityMinimum type="Float">0</intensityMinimum>
        <intensityMaximum type="Float">0</intensityMaximum>
      </intensityLimits>
      <colorLimits type="Structure">
        <colorRedMinimum type="Integer">0</colorRedMinimum>
        <colorRedMaximum type="Integer">255</colorRedMaximum>
        <colorGreenMinimum type="Integer">0</colorGreenMinimum>
        <colorGreenMaximum type="Integer">255</colorGreenMaximum>
        <colorBlueMinimum type="Integer">0</colorBlueMinimum>
        <colorBlueMaximum type="Integer">255</colorBlueMaximum>
      </colorLimits>
      <pose type="Structure">
        <rotation type="Structure">
          <w type="Float">1</w><x type="Float">0</x>
          <y type="Float">0</y><z type="Float">0</z>
        </rotation>
        <translation type="Structure">
          <x type="Float">0</x><y type="Float">0</y><z type="Float">0</z>
        </translation>
      </pose>
    </vectorChild>
  </data3D>
</e57Root>
'''


def default_xml_template():
    """Return a minimal E57 XML template (bytes) for writing new files."""
    return _DEFAULT_XML_TEMPLATE

# E57 pages are 1024 bytes; the last 4 bytes of every page hold a
# big-endian CRC-32C (Castagnoli) over the first 1020 bytes of the page.
# This was reverse-engineered from all 140,936 pages of the target files.
_CRC32C_POLY = 0x82F63B78


def _make_crc32c_tables():
    t0 = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ _CRC32C_POLY if (c & 1) else (c >> 1)
        t0.append(c)
    tables = [t0]
    for _ in range(7):
        prev = tables[-1]
        tables.append([((x >> 8) ^ t0[x & 0xFF]) for x in prev])
    return tables


_CRC32C_T = _make_crc32c_tables()


def crc32c(data):
    """CRC-32C (Castagnoli), same convention as zlib.crc32 (init/xorout 0xffffffff)."""
    t = _CRC32C_T
    t0, t1, t2, t3, t4, t5, t6, t7 = t
    c = 0xFFFFFFFF
    n = len(data)
    i = 0
    end8 = n - (n & 7)
    mv = memoryview(data)
    while i < end8:
        c ^= int.from_bytes(mv[i:i + 4], "little")
        c = (t7[c & 0xFF] ^ t6[(c >> 8) & 0xFF] ^ t5[(c >> 16) & 0xFF]
             ^ t4[(c >> 24) & 0xFF]
             ^ t3[mv[i + 4]] ^ t2[mv[i + 5]] ^ t1[mv[i + 6]] ^ t0[mv[i + 7]])
        i += 8
    while i < n:
        c = t0[(c ^ mv[i]) & 0xFF] ^ (c >> 8)
        i += 1
    return c ^ 0xFFFFFFFF


_CRC32C_TNP = tuple(np.asarray(t, dtype=np.uint32) for t in _CRC32C_T)


def crc32c_pages(buf, *, page_size=1024, data_size=1020):
    """Vectorised CRC-32C over every page prefix in a 1024-byte aligned buffer.

    Processes all pages in parallel with NumPy slicing-by-8, returning a
    ``uint32`` array of checksums (one per page).  Input may be bytes,
    bytearray, memoryview or a contiguous uint8 array whose length is a
    multiple of ``page_size``.
    """
    if page_size != 1024 or data_size != 1020:
        raise ValueError("crc32c_pages currently requires 1024/1020 layout")
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf, dtype=np.uint8).reshape(-1)
    else:
        arr = np.frombuffer(buf, dtype=np.uint8)
    n = arr.size
    if n % 1024 != 0:
        raise ValueError("buffer length must be a multiple of 1024")
    pages = n // 1024
    if pages == 0:
        return np.zeros(0, dtype=np.uint32)
    # Each page: 255 little-endian uint32 words of checksummed data + one
    # trailing checksum word.  Viewing as uint32 keeps the slicing-by-8 loop
    # in C-speed NumPy indexing instead of Python byte loops.
    words = arr.view("<u4").reshape(pages, 256)
    t0, t1, t2, t3, t4, t5, t6, t7 = _CRC32C_TNP
    c = np.full(pages, 0xFFFFFFFF, dtype=np.uint32)
    for j in range(127):
        w0 = words[:, 2 * j]
        w1 = words[:, 2 * j + 1]
        c ^= w0
        c = (t7[c & 0xFF] ^ t6[(c >> 8) & 0xFF]
             ^ t5[(c >> 16) & 0xFF] ^ t4[(c >> 24) & 0xFF]
             ^ t3[w1 & 0xFF] ^ t2[(w1 >> 8) & 0xFF]
             ^ t1[(w1 >> 16) & 0xFF] ^ t0[(w1 >> 24) & 0xFF])
    last = words[:, 254]
    for shift in (0, 8, 16, 24):
        c = t0[(c ^ ((last >> shift) & 0xFF)) & 0xFF] ^ (c >> 8)
    return (c ^ 0xFFFFFFFF).astype(np.uint32)


def stamp_page_checksums(buf):
    """Write big-endian CRC-32C page checksums into a 1024-byte-aligned
    bytearray/memoryview (in place).  Page 0 includes the 64-byte header.

    Uses the vectorised :func:`crc32c_pages` path (all pages at once).
    """
    n = len(buf)
    assert n % 1024 == 0, (n, "file must be padded to a 1024-byte page")
    pages = n // 1024
    if pages == 0:
        return
    checks = crc32c_pages(memoryview(buf))
    target = np.frombuffer(buf, dtype=np.uint8)
    if not target.flags.writeable:
        raise TypeError("stamp_page_checksums needs a writable buffer")
    be = np.asarray(checks, dtype=">u4").view(np.uint8).reshape(pages, 4)
    target.reshape(pages, 1024)[:, 1020:1024] = be


def _pack_block_header(field_lens, pad=0):
    # Next block is at hoff + h[1] + 1 (4-byte aligned), so
    # h[1] = 24 + sum(field_lens) + pad - 1.
    return struct.pack("<12H", 1, sum(field_lens) + 23 + pad, 9, *field_lens)


def _bitstream_bytes(values, width):
    """Pack values into LSB-first `width`-bit continuous bitstream bytes."""
    values = np.asarray(values, dtype=np.int64)
    n = len(values) * width
    bit_arr = np.zeros(n, dtype=np.uint8)
    for j in range(width):
        bit_arr[j::width] = ((values >> j) & 1).astype(np.uint8)
    # Pad to a whole number of bytes, then pack: bit k of byte = bit_arr[8*i + k]
    nbytes = (n + 7) // 8
    padded = np.zeros(nbytes * 8, dtype=np.uint8)
    padded[:n] = bit_arr
    out = np.zeros(nbytes, dtype=np.uint8)
    for k in range(8):
        out |= padded[k::8].astype(np.uint8) << k
    return out.tobytes()


def build_payload(X, Y, Z, I, R, G, B, row, col, width_row, width_col):
    """Build the cleaned binary payload for the given point arrays."""
    n = len(X)
    assert n == len(Y) == len(Z) == len(I) == len(R) == len(G) == len(B) == len(row) == len(col)
    f0 = np.ascontiguousarray(X, dtype="<f4").tobytes()
    f1 = np.ascontiguousarray(Y, dtype="<f4").tobytes()
    f2 = np.ascontiguousarray(Z, dtype="<f4").tobytes()
    f3 = np.ascontiguousarray(I, dtype="<f4").tobytes()
    f4 = np.ascontiguousarray(R, dtype=np.uint8).tobytes()
    f5 = np.ascontiguousarray(G, dtype=np.uint8).tobytes()
    f6 = np.ascontiguousarray(B, dtype=np.uint8).tobytes()
    f7 = _bitstream_bytes(np.asarray(row, dtype=np.int64), width_row)
    f8 = _bitstream_bytes(np.asarray(col, dtype=np.int64), width_col)

    # Split fields into blocks of BLOCK_POINTS points. Bitstream fields
    # are continuous: split the packed bitstreams at point boundaries,
    # keeping the byte-boundary carry-over in the next block.
    def split_bytes(data, per_point_bytes, count):
        step = BLOCK_POINTS * per_point_bytes
        return [data[i * step:(i + 1) * step] for i in range(count)]

    def split_bitstream(data, width, count, total_points):
        # The encoder flushes bytes so that after each block the bit
        # buffer holds exactly (cumulative_bits mod 16) bits; the
        # final block flushes everything (ceil(total_bits / 8) bytes).
        out = []
        emitted_bytes = 0
        for i in range(count):
            cum_bits = (i + 1) * BLOCK_POINTS * width if i < count - 1 \
                else total_points * width
            if i < count - 1:
                target_bytes = (cum_bits - (cum_bits % 16)) // 8
            else:
                target_bytes = (cum_bits + 7) // 8
            nbytes = target_bytes - emitted_bytes
            chunk = data[emitted_bytes:emitted_bytes + nbytes]
            if i == count - 1 and nbytes % 2:
                # The final field is padded to an even byte count.
                chunk = chunk + b"\x00"
            emitted_bytes = target_bytes
            out.append(chunk)
        return out

    nblocks = (n + BLOCK_POINTS - 1) // BLOCK_POINTS
    float_parts = [split_bytes(f, 4, nblocks) for f in (f0, f1, f2, f3)]
    rgb_parts = [split_bytes(f, 1, nblocks) for f in (f4, f5, f6)]
    row_parts = split_bitstream(f7, width_row, nblocks, n)
    col_parts = split_bitstream(f8, width_col, nblocks, n)

    buf = bytearray([80] + [0] * 15)  # 16-byte prefix (observed in targets)
    for i in range(nblocks):
        fields = [float_parts[j][i] for j in range(4)]
        fields += [rgb_parts[j][i] for j in range(3)]
        fields.append(row_parts[i])
        fields.append(col_parts[i])
        field_lens = [len(f) for f in fields]
        # Next block header is 4-byte aligned; pad after the fields.
        # h[1] = next_hoff - hoff - 1, so compute it from the pad.
        pad = (-(len(buf) + 24 + sum(field_lens))) % 4
        buf += _pack_block_header(field_lens, pad)
        for f in fields:
            buf += f
        buf += b"\x00" * pad
    return bytes(buf)


def _place_cleaned(cleaned, start_offset):
    """Place cleaned bytes at raw offsets starting at `start_offset`,
    skipping the 4 filler bytes at offsets % 1024 in 1020..1023.

    Returns (raw_bytes, next_offset) where raw_bytes is the raw span
    from start_offset to the position just after the last cleaned byte,
    with filler positions zero-filled.  Copies page-sized chunks instead of
    looping per byte.
    """
    cleaned = bytes(cleaned)
    n = len(cleaned)
    if n == 0:
        return b"", start_offset
    out = bytearray()
    pos = start_offset
    i = 0
    while i < n:
        mod = pos & 1023
        if mod >= 1020:
            pad = 1024 - mod
            out.extend(b"\x00" * pad)
            pos += pad
            mod = 0
        take = min(1020 - mod, n - i)
        out.extend(cleaned[i:i + take])
        i += take
        pos += take
    return bytes(out), pos


def _serialize_xml_root(root):
    import xml.etree.ElementTree as ET
    import re
    ET.register_namespace("", "http://www.astm.org/COMMIT/E57/2010-e57-v1.0")
    ET.register_namespace("blk360", "urn:blk360tool:e57:1.0")
    xml_bytes = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
    xml_bytes = re.sub(
        rb'(<[\w:.-]+ type="String">)([^<]+)(</[\w:.-]+>)',
        rb"\1<![CDATA[\2]]>\3", xml_bytes,
    )
    xml_bytes = xml_bytes.replace(b"<?xml version='1.0' encoding='UTF-8'?>",
                                  b'<?xml version="1.0" encoding="UTF-8"?>')
    xml_bytes = xml_bytes.replace(b' />', b'/>')
    xml_bytes = xml_bytes.replace(
        b'<e57Root xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0" '
        b'xmlns:blk360="urn:blk360tool:e57:1.0" type="Structure">',
        b'<e57Root type="Structure"\n'
        b'         xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0"\n'
        b'         xmlns:blk360="urn:blk360tool:e57:1.0">')
    if not xml_bytes.endswith(b"\n"):
        xml_bytes += b"\n"
    return xml_bytes


def _apply_scan_element_stats(vc, stats, *, scan_name=None,
                              description=None, file_offset=None):
    import xml.etree.ElementTree as ET

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    n = int(stats["n"])
    row_max = int(stats["row_max"])
    col_max = int(stats["col_max"])
    xmin, xmax = stats["xmin"], stats["xmax"]
    ymin, ymax = stats["ymin"], stats["ymax"]
    zmin, zmax = stats["zmin"], stats["zmax"]
    imin, imax = stats["imin"], stats["imax"]
    bounds_vals = {
        "xMinimum": repr(float(xmin)), "xMaximum": repr(float(xmax)),
        "yMinimum": repr(float(ymin)), "yMaximum": repr(float(ymax)),
        "zMinimum": repr(float(zmin)), "zMaximum": repr(float(zmax)),
    }
    if scan_name is not None:
        for el in vc.iter():
            if local(el.tag) == "name":
                el.text = str(scan_name)
                break
    if description is not None:
        d_el = None
        for ch in vc:
            if local(ch.tag) == "description":
                d_el = ch
                break
        if d_el is None:
            d_el = ET.SubElement(
                vc, "{http://www.astm.org/COMMIT/E57/2010-e57-v1.0}description",
                {"type": "String"})
        d_el.text = str(description)
    mins = {"cartesianX": xmin, "cartesianY": ymin,
            "cartesianZ": zmin, "intensity": imin}
    maxs = {"cartesianX": xmax, "cartesianY": ymax,
            "cartesianZ": zmax, "intensity": imax}
    for el in vc.iter():
        name = local(el.tag)
        if name == "points" and "recordCount" in el.attrib:
            el.set("recordCount", str(n))
            if file_offset is not None:
                el.set("fileOffset", str(int(file_offset)))
            else:
                el.set("fileOffset", "48")
        elif name == "rowMaximum":
            el.text = str(row_max)
        elif name == "columnMaximum":
            el.text = str(col_max)
        elif name in mins and "minimum" in el.attrib:
            el.set("minimum", repr(float(mins[name])))
            el.set("maximum", repr(float(maxs[name])))
            el.text = repr(float(mins[name]))
        elif name in ("rowIndex", "columnIndex") and "minimum" in el.attrib:
            el.set("minimum", "0")
            el.set("maximum", str(row_max if name == "rowIndex" else col_max))
            if not (el.text or "").strip():
                el.text = "0"
        elif name in bounds_vals:
            el.text = bounds_vals[name]
    for el in vc.iter():
        if local(el.tag) == "cartesianBounds":
            for child in el:
                nm = local(child.tag)
                if nm == "x" and "minimum" in child.attrib:
                    child.set("minimum", repr(float(xmin)))
                    child.set("maximum", repr(float(xmax)))
                elif nm == "y" and "minimum" in child.attrib:
                    child.set("minimum", repr(float(ymin)))
                    child.set("maximum", repr(float(ymax)))
                elif nm == "z" and "minimum" in child.attrib:
                    child.set("minimum", repr(float(zmin)))
                    child.set("maximum", repr(float(zmax)))
    for el in vc.iter():
        if local(el.tag) == "intensityLimits":
            for child in el:
                nm = local(child.tag)
                if nm == "intensityMinimum":
                    child.text = repr(float(imin))
                elif nm == "intensityMaximum":
                    child.text = repr(float(imax))


def _update_xml_bytes(xml_template_bytes, *, n, xmin, xmax, ymin, ymax,
                     zmin, zmax, imin, imax, row_max, col_max,
                     scan_name=None, description=None):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_template_bytes)

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    mins = {"cartesianX": float(xmin), "cartesianY": float(ymin),
            "cartesianZ": float(zmin), "intensity": float(imin)}
    maxs = {"cartesianX": float(xmax), "cartesianY": float(ymax),
            "cartesianZ": float(zmax), "intensity": float(imax)}
    bounds_vals = {
        "xMinimum": repr(float(xmin)), "xMaximum": repr(float(xmax)),
        "yMinimum": repr(float(ymin)), "yMaximum": repr(float(ymax)),
        "zMinimum": repr(float(zmin)), "zMaximum": repr(float(zmax)),
    }
    if scan_name is not None:
        for el in root.iter():
            if local(el.tag) == "name":
                el.text = str(scan_name)
                break
    if description is not None:
        vc_el = None
        for el in root.iter():
            if local(el.tag) == "vectorChild":
                vc_el = el
                break
        if vc_el is not None:
            d_el = None
            for ch in vc_el:
                if local(ch.tag) == "description":
                    d_el = ch
                    break
            if d_el is None:
                d_el = ET.SubElement(
                    vc_el,
                    "{http://www.astm.org/COMMIT/E57/2010-e57-v1.0}description",
                    {"type": "String"})
            d_el.text = str(description)
    for el in root.iter():
        name = local(el.tag)
        if name == "points" and "recordCount" in el.attrib:
            el.set("recordCount", str(n))
            el.set("fileOffset", "48")
        elif name == "rowMaximum":
            el.text = str(row_max)
        elif name == "columnMaximum":
            el.text = str(col_max)
        elif name in mins and "minimum" in el.attrib:
            el.set("minimum", repr(mins[name]))
            el.set("maximum", repr(maxs[name]))
            el.text = repr(mins[name])
        elif name in ("rowIndex", "columnIndex") and "minimum" in el.attrib:
            el.set("minimum", "0")
            el.set("maximum", str(row_max if name == "rowIndex" else col_max))
            if not (el.text or "").strip():
                el.text = "0"
        elif name in bounds_vals:
            el.text = bounds_vals[name]
    # Support templates with legacy x/y/z cartesianBounds children too.
    for el in root.iter():
        if local(el.tag) == "cartesianBounds":
            for child in el:
                nm = local(child.tag)
                if nm == "x" and "minimum" in child.attrib:
                    child.set("minimum", repr(float(xmin)))
                    child.set("maximum", repr(float(xmax)))
                elif nm == "y" and "minimum" in child.attrib:
                    child.set("minimum", repr(float(ymin)))
                    child.set("maximum", repr(float(ymax)))
                elif nm == "z" and "minimum" in child.attrib:
                    child.set("minimum", repr(float(zmin)))
                    child.set("maximum", repr(float(zmax)))
    # intensity limits should cover the written intensity values.
    for el in root.iter():
        if local(el.tag) == "intensityLimits":
            for child in el:
                nm = local(child.tag)
                if nm == "intensityMinimum":
                    child.text = repr(float(imin))
                elif nm == "intensityMaximum":
                    child.text = repr(float(imax))
    ET.register_namespace("", "http://www.astm.org/COMMIT/E57/2010-e57-v1.0")
    ET.register_namespace("blk360", "urn:blk360tool:e57:1.0")
    xml_bytes = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
    # pye57 writes String values as CDATA; restore that form.
    import re
    xml_bytes = re.sub(
        rb'(<[\w:.-]+ type="String">)([^<]+)(</[\w:.-]+>)',
        rb"\1<![CDATA[\2]]>\3", xml_bytes,
    )
    xml_bytes = xml_bytes.replace(b"<?xml version='1.0' encoding='UTF-8'?>",
                                  b'<?xml version="1.0" encoding="UTF-8"?>')
    xml_bytes = xml_bytes.replace(b' />', b'/>')
    xml_bytes = xml_bytes.replace(
        b'<e57Root xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0" '
        b'xmlns:blk360="urn:blk360tool:e57:1.0" type="Structure">',
        b'<e57Root type="Structure"\n'
        b'         xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0"\n'
        b'         xmlns:blk360="urn:blk360tool:e57:1.0">')
    if not xml_bytes.endswith(b"\n"):
        xml_bytes += b"\n"
    return xml_bytes


def _raw_span(cleaned_len, start_offset):
    pos = int(start_offset)
    remaining = int(cleaned_len)
    total = 0
    while remaining > 0:
        mod = pos & 1023
        if mod >= 1020:
            pad = 1024 - mod
            pos += pad
            total += pad
            mod = 0
        take = min(1020 - mod, remaining)
        pos += take
        total += take
        remaining -= take
    return total, pos


class _BitstreamStream:
    """Encode LSB-first bitstream values into E57 per-block fields."""

    def __init__(self, width):
        self.width = int(width)
        self.carry = 0
        self.carry_bits = 0

    def feed(self, values, *, final=False):
        values = np.asarray(values, dtype=np.int64)
        block = _bitstream_bytes(values, self.width)
        nbits = len(values) * self.width
        combined = self.carry | (int.from_bytes(block, "little") << self.carry_bits)
        total_bits = self.carry_bits + nbits
        if final:
            nbytes = (total_bits + 7) // 8
            if nbytes % 2:
                nbytes += 1
            out = combined.to_bytes(nbytes, "little")
            self.carry = 0
            self.carry_bits = 0
            return out
        out_bits = (total_bits // 16) * 16
        out_bytes = out_bits // 8
        if out_bytes:
            out = (combined & ((1 << out_bits) - 1)).to_bytes(out_bytes, "little")
        else:
            out = b""
        self.carry = combined >> out_bits
        self.carry_bits = total_bits - out_bits
        return out


def _write_block(f, fields, payload_len):
    field_lens = [len(x) for x in fields]
    total = 24 + sum(field_lens)
    pad = (-(payload_len + total)) % 4
    hdr = _pack_block_header(field_lens, pad)
    f.write(hdr)
    for x in fields:
        f.write(x)
    if pad:
        f.write(b"\x00" * pad)
    return payload_len + total + pad


_STAGE_DTYPE = np.dtype([
    ("X", "<f4"), ("Y", "<f4"), ("Z", "<f4"), ("I", "<f4"),
    ("R", "u1"), ("G", "u1"), ("B", "u1"),
    ("row", "<i8"), ("col", "<i8"),
])


def write_e57_stream(path, chunks, xml_template_bytes, record_count=None, *,
                     scan_name=None, description=None):
    """Stream point chunks to an E57 file with bounded peak memory.

    Chunks are iterable dicts with X,Y,Z,I,R,G,B,row,col arrays.  They are
    staged to a temporary fixed-record file (so only one block of 2250
    points is in memory at a time while encoding), then written atomically.
    Returns the same info dict as :func:`write_e57`.
    """
    import tempfile
    import os as _os
    directory = _os.path.dirname(_os.path.abspath(path)) or "."
    _os.makedirs(directory, exist_ok=True)
    fd, stage_path = tempfile.mkstemp(prefix=".e57stage.", suffix=".bin",
                                      dir=directory)
    _os.close(fd)
    fd, payload_path = tempfile.mkstemp(prefix=".e57payload.", suffix=".bin",
                                        dir=directory)
    _os.close(fd)
    try:
        n = 0
        xmin = ymin = zmin = imin = float("inf")
        xmax = ymax = zmax = imax = float("-inf")
        row_max = col_max = 0
        with open(stage_path, "wb") as sf:
            for chunk in chunks:
                arr = np.empty(len(chunk["X"]), dtype=_STAGE_DTYPE)
                for k in arr.dtype.names:
                    arr[k] = np.asarray(chunk[k]).astype(arr.dtype[k].type,
                                                          copy=False)
                if len(arr) == 0:
                    continue
                sf.write(arr.tobytes())
                n += len(arr)
                xmin = min(xmin, float(arr["X"].min()))
                xmax = max(xmax, float(arr["X"].max()))
                ymin = min(ymin, float(arr["Y"].min()))
                ymax = max(ymax, float(arr["Y"].max()))
                zmin = min(zmin, float(arr["Z"].min()))
                zmax = max(zmax, float(arr["Z"].max()))
                imin = min(imin, float(arr["I"].min()))
                imax = max(imax, float(arr["I"].max()))
                row_max = max(row_max, int(arr["row"].max()))
                col_max = max(col_max, int(arr["col"].max()))
        if n == 0:
            raise ValueError("write_e57_stream needs at least one point")
        if record_count is not None and int(record_count) != n:
            raise ValueError(f"record_count {record_count} != staged points {n}")
        width_row = math.ceil(math.log2(row_max + 1))
        width_col = math.ceil(math.log2(col_max + 1))
        row_bs = _BitstreamStream(width_row)
        col_bs = _BitstreamStream(width_col)
        payload_len = 0
        with open(payload_path, "wb") as pf:
            pf.write(bytes([80]) + bytes(15))
            payload_len = 16
            processed = 0
            with open(stage_path, "rb") as sf:
                while processed < n:
                    count = min(BLOCK_POINTS, n - processed)
                    data = sf.read(count * _STAGE_DTYPE.itemsize)
                    block = np.frombuffer(data, dtype=_STAGE_DTYPE)
                    final = (processed + count >= n)
                    fields = [
                        np.ascontiguousarray(block["X"], dtype="<f4").tobytes(),
                        np.ascontiguousarray(block["Y"], dtype="<f4").tobytes(),
                        np.ascontiguousarray(block["Z"], dtype="<f4").tobytes(),
                        np.ascontiguousarray(block["I"], dtype="<f4").tobytes(),
                        np.ascontiguousarray(block["R"], dtype=np.uint8).tobytes(),
                        np.ascontiguousarray(block["G"], dtype=np.uint8).tobytes(),
                        np.ascontiguousarray(block["B"], dtype=np.uint8).tobytes(),
                        row_bs.feed(block["row"], final=final),
                        col_bs.feed(block["col"], final=final),
                    ]
                    payload_len = _write_block(pf, fields, payload_len)
                    processed += count
        xml_bytes = _update_xml_bytes(
            xml_template_bytes, n=n, xmin=xmin, xmax=xmax,
            ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax,
            imin=imin, imax=imax, row_max=row_max, col_max=col_max,
            scan_name=scan_name, description=description)
        raw_payload_len, xml_offset = _raw_span(payload_len, 64)
        raw_xml_len, end_pos = _raw_span(len(xml_bytes), xml_offset)
        file_size = end_pos + ((-end_pos) % 1024)
        header = struct.pack("<8s7Q", b"ASTM-E57", 1, file_size, xml_offset,
                             len(xml_bytes), 1024, 1, payload_len + 16)
        with atomic_output(path) as tmp:
            with open(tmp, "wb") as out:
                out.write(header)
                pos = 64
                with open(payload_path, "rb") as pf:
                    while True:
                        chunk = pf.read(1 << 20)
                        if not chunk:
                            break
                        raw, pos = _place_cleaned(chunk, pos)
                        out.write(raw)
                for i in range(0, len(xml_bytes), 1 << 20):
                    raw, pos = _place_cleaned(xml_bytes[i:i + (1 << 20)], pos)
                    out.write(raw)
                if pos < file_size:
                    out.write(b"\x00" * (file_size - pos))
            # Stamp page checksums in aligned chunks.
            with open(tmp, "r+b") as f:
                off = 0
                chunk_pages = 8192
                while off < file_size:
                    ln = min(chunk_pages * 1024, file_size - off)
                    f.seek(off)
                    buf = bytearray(f.read(ln))
                    stamp_page_checksums(buf)
                    f.seek(off)
                    f.write(buf)
                    off += ln
        return {"file_size": file_size, "xml_offset": xml_offset,
                "payload_cleaned": payload_len, "xml_cleaned": len(xml_bytes)}
    finally:
        for p in (stage_path, payload_path):
            try:
                _os.unlink(p)
            except OSError:
                pass


def _scan_stats(points):
    X = np.asarray(points["X"])
    Y = np.asarray(points["Y"])
    Z = np.asarray(points["Z"])
    I = np.asarray(points["I"])
    row = np.asarray(points["row"])
    col = np.asarray(points["col"])
    return {
        "n": int(len(X)),
        "xmin": float(X.min()), "xmax": float(X.max()),
        "ymin": float(Y.min()), "ymax": float(Y.max()),
        "zmin": float(Z.min()), "zmax": float(Z.max()),
        "imin": float(I.min()), "imax": float(I.max()),
        "row_max": int(row.max()), "col_max": int(col.max()),
    }


def write_e57_scans(path, point_sets, xml_template_bytes, *,
                    scan_names=None, descriptions=None):
    """Write multiple point sets as multiple data3D scans in one E57 file."""
    import copy
    import xml.etree.ElementTree as ET
    point_sets = list(point_sets)
    if not point_sets:
        raise ValueError("write_e57_scans needs at least one scan")
    if scan_names is None:
        scan_names = [None] * len(point_sets)
    if descriptions is None:
        descriptions = [None] * len(point_sets)
    sections = []
    raw_pos = 48
    for pts in point_sets:
        X = np.asarray(pts["X"]); Y = np.asarray(pts["Y"])
        Z = np.asarray(pts["Z"]); I = np.asarray(pts["I"])
        R = np.asarray(pts["R"]); G = np.asarray(pts["G"])
        B = np.asarray(pts["B"]); row = np.asarray(pts["row"])
        col = np.asarray(pts["col"])
        st = _scan_stats(pts)
        wr = max(0, math.ceil(math.log2(st["row_max"] + 1)))
        wc = max(0, math.ceil(math.log2(st["col_max"] + 1)))
        payload = build_payload(X, Y, Z, I, R, G, B, row, col, wr, wc)
        blocks = payload[16:]
        # Keep the 32-byte section header inside a page data region.
        if (raw_pos & 1023) > 1020 - 32:
            raw_pos = ((raw_pos // 1024) + 1) * 1024
        header_off = raw_pos
        data_off = header_off + 32
        sec_hdr = struct.pack("<4Q", 1, len(blocks) + 32, data_off, 0)
        raw_blocks, end_pos = _place_cleaned(blocks, data_off)
        sections.append({
            "header_off": header_off, "data_off": data_off,
            "sec_hdr": sec_hdr, "raw_blocks": raw_blocks, "stats": st,
        })
        raw_pos = end_pos
    # Build XML with one vectorChild per scan.
    root = ET.fromstring(xml_template_bytes)
    data3d = None
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] == "data3D":
            data3d = el
            break
    if data3d is None:
        raise ValueError("XML template has no data3D element")

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    base = None
    for ch in data3d:
        if local(ch.tag) == "vectorChild":
            base = ch
            break
    if base is None:
        raise ValueError("XML template has no vectorChild")
    for ch in list(data3d):
        data3d.remove(ch)
    for i, sec in enumerate(sections):
        vc = copy.deepcopy(base)
        data3d.append(vc)
        _apply_scan_element_stats(
            vc, sec["stats"], scan_name=scan_names[i],
            description=descriptions[i], file_offset=sec["header_off"])
    xml_bytes = _serialize_xml_root(root)
    xml_offset = raw_pos
    raw_xml, end_pos = _place_cleaned(xml_bytes, xml_offset)
    file_size = end_pos + ((-end_pos) % 1024)
    header = struct.pack("<8s5Q", b"ASTM-E57", 1, file_size, xml_offset,
                         len(xml_bytes), 1024)
    with atomic_output(path) as tmp:
        with open(tmp, "wb") as f:
            f.write(header)
            for sec in sections:
                f.write(sec["sec_hdr"])
                f.write(sec["raw_blocks"])
            f.write(raw_xml)
            if end_pos < file_size:
                f.write(b"\x00" * (file_size - end_pos))
        # Stamp page checksums in aligned chunks.
        with open(tmp, "r+b") as f:
            off = 0
            while off < file_size:
                ln = min(8192 * 1024, file_size - off)
                f.seek(off)
                buf = bytearray(f.read(ln))
                stamp_page_checksums(buf)
                f.seek(off)
                f.write(buf)
                off += ln
    return {"file_size": file_size, "xml_offset": xml_offset,
            "xml_cleaned": len(xml_bytes),
            "scans": len(sections),
            "payload_cleaned": sum(len(s["raw_blocks"]) for s in sections)}


def write_e57(path, points, xml_template_bytes, record_count=None, *,
              scan_name=None, description=None):
    """Write points (dict with X,Y,Z,I,R,G,B,row,col) to an E57 file.

    xml_template_bytes: a cleaned XML document (from e57read.clean_xml)
    whose recordCount/indexBounds/cartesianBounds will be updated.
    """
    import xml.etree.ElementTree as ET

    X, Y, Z, I = points["X"], points["Y"], points["Z"], points["I"]
    R, G, B = points["R"], points["G"], points["B"]
    row, col = points["row"], points["col"]
    n = len(X)
    row_max = int(row.max())
    col_max = int(col.max())
    width_row = math.ceil(math.log2(row_max + 1))
    width_col = math.ceil(math.log2(col_max + 1))

    payload = build_payload(X, Y, Z, I, R, G, B, row, col, width_row, width_col)

    xml_bytes = _update_xml_bytes(
        xml_template_bytes, n=n,
        xmin=float(X.min()), xmax=float(X.max()),
        ymin=float(Y.min()), ymax=float(Y.max()),
        zmin=float(Z.min()), zmax=float(Z.max()),
        imin=float(I.min()), imax=float(I.max()),
        row_max=row_max, col_max=col_max,
        scan_name=scan_name, description=description)

    # Assemble: header (64 B), payload, xml. Cleaned bytes are placed
    # at raw offsets skipping the 4 filler bytes per 1024 block. The
    # file is padded to a full 1024-byte block at the end.
    raw_payload, xml_offset = _place_cleaned(payload, 64)
    raw_xml, file_size = _place_cleaned(xml_bytes, xml_offset)
    pad = (-file_size) % 1024
    raw_xml += b"\x00" * pad
    file_size += pad
    header = struct.pack("<8s7Q", b"ASTM-E57", 1, file_size, xml_offset,
                         len(xml_bytes), 1024, 1, len(payload) + 16)
    buf = bytearray(header)
    buf += raw_payload
    buf += raw_xml
    assert len(buf) == file_size
    stamp_page_checksums(buf)
    with atomic_output(path) as tmp:
        with open(tmp, "wb") as f:
            f.write(buf)
    return {"file_size": file_size, "xml_offset": xml_offset,
            "payload_cleaned": len(payload), "xml_cleaned": len(xml_bytes)}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "work")
    from e57read import read_points, clean_xml
    import numpy as np

    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else "test_out.e57"
    pts = read_points(src)
    info = write_e57(dst, pts, clean_xml(src))
    print("wrote", dst, info)
    # Round-trip check
    back = read_points(dst)
    for k in pts:
        print(k, "exact match:", np.array_equal(pts[k], back[k]))
