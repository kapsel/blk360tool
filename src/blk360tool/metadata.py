"""Raw capture metadata -> E57 XML template for raw-generated E57 files.

The raw BLK360 capture side files contain the device/setup metadata, the exact
acquisition start/end timestamps (Unix time, UTC), and the IMU tilt entry that the vendor
E57 XML carries.  This module collects those values and injects them into the
standard minimal E57 XML template from :mod:`blk360tool.e57write`, so a
raw-generated E57 can be written with:

    template = build_e57_template(raw_dir="raw", seq=24, scan=1771)
    write_points_e57("out.e57", points, xml_template_bytes=template)

Metadata sources
----------------
dataentry_*.proto
    Scan entries (kind_id 1, or kind_id 2 / subtype 1) identify the scan
    entry id, sequence, timestamp and geometry via
    :func:`blk360tool.colour.parse_dataentry_proto`.
    IMU entries are ``kind_id == 2`` and ``subtype == 3``; their field 9 is a
    nested protobuf with two fixed64 little-endian doubles ``tiltX, tiltY``.
    They are parsed independently with :func:`blk360tool.core.parse_proto`
    (the generic dataentry parser classifies subtype 3 as a photo because it
    has no field 7).
datasequence_*.proto
    Device name/serial/firmware/setup via
    :func:`blk360tool.colour.parse_datasequence_proto`.  Top-level fields 2
    and 3 are the sequence start/end Unix timestamps (nested fields 1 =
    seconds, 2 = nanoseconds).  Field 15 / field 3 / field 6 carries the hardware
    revision (e.g. ``V1``).

Derived values
--------------
Capture files store Unix time (UTC).  E57 ``dateTimeValue`` is GPS time, so
``acquisitionStart``/``acquisitionEnd`` are the capture times minus
``315964782`` seconds (GPS epoch 315964800 minus the 18 s GPS-UTC leap-second
offset for these captures).

``gravityUp = (tiltX, -tiltY, sqrt(1 - tiltX^2 - tiltY^2))``
    True up direction in the scan point frame.

E57 pose rotation quaternion (w, x, y, z)
    ``normalize([1 + gz, gy, -gx, 0])`` where ``(gx, gy, gz) = gravityUp``.
    This is the minimal rotation taking ``gravityUp`` to +Z, matching the
    vendor E57 pose rotation.

Custom elements in namespace ``urn:blk360tool:e57:1.0``:
``blk360:imu`` (when an IMU entry exists) and ``blk360:raw``.
"""
from __future__ import annotations

import math
import os
import struct
import xml.etree.ElementTree as ET

from . import colour
from . import core
from .e57write import default_xml_template

E57_NS = "http://www.astm.org/COMMIT/E57/2010-e57-v1.0"
BLK360_NS = "urn:blk360tool:e57:1.0"

GPS_TO_UNIX_OFFSET = 315964782.0
DEFAULT_DURATION_S = 276.4
DEFAULT_MODEL = "BLK360 G1"
DEFAULT_HARDWARE = "V1"
DEFAULT_IMU_DESCRIPTION = (
    "BLK360 G1 IMU entry (Xsens). tiltX/tiltY: scanner-reported tilt of the "
    "head rotation axis [rad]. gravityUp: true up direction in this scan's "
    "point frame (the standard pose rotates it to +z). stations: 8 static "
    "head positions, acc m/s^2, gyro rad/s, headAngle rad. rawSamples: "
    "50 Hz, sampleTimeFine 10 kHz."
)

# Plausible Unix timestamp window (2000-01-01 .. 2100-01-01).
_MIN_PLAUSIBLE_UNIX = 946684800.0
_MAX_PLAUSIBLE_UNIX = 4102444800.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _e57(name: str) -> str:
    return f"{{{E57_NS}}}{name}"


def _blk360(name: str) -> str:
    return f"{{{BLK360_NS}}}{name}"


def _plausible_unix(t) -> bool:
    if t is None:
        return False
    try:
        t = float(t)
    except (TypeError, ValueError):
        return False
    return math.isfinite(t) and _MIN_PLAUSIBLE_UNIX <= t <= _MAX_PLAUSIBLE_UNIX


def _varint_field(pb, field):
    for f, w, v in pb:
        if f == field and w == 0:
            return v
    return None


def _bytes_field(pb, field):
    for f, w, v in pb:
        if f == field and w == 2:
            return v
    return None


# ---------------------------------------------------------------------------
# Protobuf side-file parsing
# ---------------------------------------------------------------------------


def _parse_sequence_extras(path: str) -> dict:
    """Read acquisition start/end (Unix time) and hardware revision."""
    out = {"start_unix": None, "end_unix": None, "hardware": None}
    try:
        with open(path, "rb") as f:
            pb = core.parse_proto(f.read())
    except (OSError, ValueError):
        return out

    for field, key in ((2, "start_unix"), (3, "end_unix")):
        blob = _bytes_field(pb, field)
        if not blob:
            continue
        try:
            sub = core.parse_proto(blob)
        except (ValueError, IndexError):
            continue
        sec = _varint_field(sub, 1)
        nsec = _varint_field(sub, 2) or 0
        if sec is not None:
            out[key] = float(sec) + float(nsec) / 1e9

    f15 = _bytes_field(pb, 15)
    if f15:
        try:
            p15 = core.parse_proto(f15)
            f3 = _bytes_field(p15, 3)
            if f3:
                p3 = core.parse_proto(f3)
                hw = _bytes_field(p3, 6)
                if hw:
                    out["hardware"] = hw.decode(errors="replace").strip() or None
        except (ValueError, IndexError):
            pass
    return out


def _parse_imu_proto(path: str) -> dict:
    """Parse an IMU dataentry proto independently of colour's classifier.

    Returns ``kind_id``, ``subtype``, ``entry_id``, ``sequence``,
    ``timestamp`` and ``tiltX``/``tiltY`` (None if field 9 is absent).
    """
    with open(path, "rb") as f:
        pb = core.parse_proto(f.read())
    out = {
        "file": os.path.basename(path),
        "kind_id": _varint_field(pb, 1),
        "subtype": _varint_field(pb, 2),
        "entry_id": _varint_field(pb, 3),
        "sequence": _varint_field(pb, 4),
        "timestamp": _varint_field(pb, 5),
        "tiltX": None,
        "tiltY": None,
    }
    f9 = _bytes_field(pb, 9)
    if not f9:
        return out
    vals = []
    try:
        sub = core.parse_proto(f9)
        for _, wire, value in sub:
            if wire == 1 and isinstance(value, (bytes, bytearray)) and len(value) == 8:
                vals.append(struct.unpack("<d", value)[0])
            elif wire == 2 and isinstance(value, (bytes, bytearray)) and len(value) == 8:
                # Be tolerant if a future capture omits the nested wrapper.
                vals.append(struct.unpack("<d", value)[0])
    except (ValueError, IndexError):
        pass
    if len(vals) < 2 and len(f9) == 16:
        vals = list(struct.unpack("<dd", f9))
    if len(vals) >= 2:
        out["tiltX"], out["tiltY"] = float(vals[0]), float(vals[1])
    return out


def gravity_up(tilt_x: float, tilt_y: float) -> tuple[float, float, float]:
    """True up direction in the scan point frame from the IMU tilt."""
    tx, ty = float(tilt_x), float(tilt_y)
    return tx, -ty, math.sqrt(max(0.0, 1.0 - tx * tx - ty * ty))


def pose_quaternion(tilt_x: float, tilt_y: float) -> tuple[float, float, float, float]:
    """E57 pose rotation (w, x, y, z): the minimal rotation taking
    :func:`gravity_up` to +Z."""
    gx, gy, gz = gravity_up(tilt_x, tilt_y)
    qw, qx, qy, qz = 1.0 + gz, gy, -gx, 0.0
    qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qn > 0.0:
        return qw / qn, qx / qn, qy / qn, qz / qn
    return 1.0, 0.0, 0.0, 0.0


def _parse_imu_bin(bin_path: str) -> dict:
    """Parse an IMU entry ``dataentry_<id>.bin`` into stations/raw samples."""
    out = {"stations": [], "rawSamples": [], "raw_sample_count": 0}
    if not bin_path or not os.path.exists(bin_path):
        return out
    try:
        with open(bin_path, "rb") as f:
            top = core.parse_proto(f.read())
    except (OSError, ValueError, IndexError):
        return out

    def _f32(blob):
        return struct.unpack("<f", blob)[0] if len(blob) == 4 else 0.0

    for field, wire, blob in top:
        if field != 1 or wire != 2:
            continue
        try:
            spb = core.parse_proto(blob)
        except (ValueError, IndexError):
            continue
        st_idx = len(out["stations"])
        st = {
            "nSamples": 0, "accX": 0.0, "accY": 0.0, "accZ": 0.0,
            "gyroZ": 0.0, "accSdX": 0.0, "accSdY": 0.0, "accSdZ": 0.0,
            "gyroSdZ": 0.0, "slowSamples": 0, "headAngle": 0.0,
            "rawSamples": [],
        }
        for sf, sw, sv in spb:
            if sf == 1 and sw == 0:
                st["nSamples"] = int(sv)
            elif sf == 2 and sw == 5:
                st["accX"] = _f32(sv)
            elif sf == 3 and sw == 5:
                st["accY"] = _f32(sv)
            elif sf == 4 and sw == 5:
                st["accZ"] = _f32(sv)
            elif sf == 5 and sw == 5:
                st["gyroZ"] = _f32(sv)
            elif sf == 6 and sw == 5:
                st["accSdX"] = _f32(sv)
            elif sf == 7 and sw == 5:
                st["accSdY"] = _f32(sv)
            elif sf == 8 and sw == 5:
                st["accSdZ"] = _f32(sv)
            elif sf == 9 and sw == 5:
                st["gyroSdZ"] = _f32(sv)
            elif sf == 10 and sw == 0:
                st["slowSamples"] = int(sv)
            elif sf == 11 and sw == 1 and len(sv) == 8:
                st["headAngle"] = struct.unpack("<d", sv)[0]
            elif sf == 16 and sw == 2:
                try:
                    rpb = core.parse_proto(sv)
                except (ValueError, IndexError):
                    continue
                sample = {
                    "station": st_idx,
                    "packetCounter": 0, "sampleTimeFine": 0,
                    "accX": 0.0, "accY": 0.0, "accZ": 0.0,
                    "gyrX": 0.0, "gyrY": 0.0, "gyrZ": 0.0,
                    "magX": 0.0, "magY": 0.0, "magZ": 0.0,
                }
                for rf, rw, rv in rpb:
                    if rw == 0:
                        if rf == 1:
                            sample["packetCounter"] = int(rv)
                        elif rf == 2:
                            sample["sampleTimeFine"] = int(rv)
                    elif rw == 5:
                        key = {3: "accX", 4: "accY", 5: "accZ",
                               6: "gyrX", 7: "gyrY", 8: "gyrZ",
                               9: "magX", 10: "magY", 11: "magZ"}.get(rf)
                        if key is not None:
                            sample[key] = _f32(rv)
                st["rawSamples"].append(sample)
        out["stations"].append(st)
    out["rawSamples"] = [s for st in out["stations"]
                         for s in st["rawSamples"]]
    out["raw_sample_count"] = len(out["rawSamples"])
    return out


def _fit_imu(stations: list[dict]) -> dict:
    """Least-squares gravity/bias fit over static station means."""
    rows = []
    obs = []
    for st in stations:
        th = float(st.get("headAngle", 0.0))
        c, sn = math.cos(th), math.sin(th)
        rows.append([1.0, 0.0, c, -sn])
        obs.append(float(st.get("accX", 0.0)))
        rows.append([0.0, 1.0, sn, c])
        obs.append(float(st.get("accY", 0.0)))
    if not rows:
        return None
    import numpy as np
    A = np.asarray(rows, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    bx, by, p, q = [float(v) for v in sol]
    resid = A @ sol - y
    rms = float(np.sqrt(np.mean(resid * resid)))
    ax = float(np.mean([st.get("accX", 0.0) for st in stations]))
    ay = float(np.mean([st.get("accY", 0.0) for st in stations]))
    az = float(np.mean([st.get("accZ", 0.0) for st in stations]))
    gmag = math.sqrt(ax * ax + ay * ay + az * az)
    if gmag <= 1e-12:
        gmag = 1.0
    return {
        "biasX": bx, "biasY": by, "gravityMagnitude": float(gmag),
        "rms": rms, "tiltX": -p / gmag, "tiltY": -q / gmag,
    }


def _imu_quality(stations: list[dict], raw_samples: list[dict]) -> dict:
    """Summary stability metrics for scan-quality checks/reporting."""
    import numpy as np
    gz = np.asarray([s.get("gyrZ", 0.0) for s in raw_samples], dtype=float)
    accs = np.asarray([[s.get("accX", 0.0), s.get("accY", 0.0),
                        s.get("accZ", 0.0)] for s in raw_samples], dtype=float)
    mags = np.asarray([[s.get("magX", 0.0), s.get("magY", 0.0),
                        s.get("magZ", 0.0)] for s in raw_samples], dtype=float)
    out = {
        "station_count": len(stations),
        "raw_sample_count": len(raw_samples),
        "gyro_z_mean": float(gz.mean()) if len(gz) else 0.0,
        "gyro_z_std": float(gz.std()) if len(gz) else 0.0,
        "acc_std": accs.std(axis=0).tolist() if len(accs) else [0.0] * 3,
        "mag_mean": mags.mean(axis=0).tolist() if len(mags) else [0.0] * 3,
        "mag_std": mags.std(axis=0).tolist() if len(mags) else [0.0] * 3,
        "motion_suspected": bool(len(gz) and abs(float(gz.mean())) > 0.02),
    }
    return out


def _is_imu_item(item: dict) -> bool:
    kind_id = item.get("kind_id")
    subtype = item.get("subtype")
    return (kind_id == 2 and subtype == 3) or kind_id == 3


def _item_proto_path(raw_dir: str, item: dict) -> str:
    fn = item.get("file")
    if fn:
        return os.path.join(raw_dir, fn)
    entry_id = item.get("entry_id")
    return os.path.join(raw_dir, f"dataentry_{entry_id}.proto")


# ---------------------------------------------------------------------------
# Metadata resolution
# ---------------------------------------------------------------------------


def _derive_model(device_name: str | None) -> str:
    name = (device_name or "").strip()
    upper = name.upper()
    if "BLK360" in upper:
        # Current captures are all first-generation BLK360 units; keep a
        # simple default unless the device string itself names a variant.
        if "G2" in upper or "PLUS" in upper:
            return "BLK360 G2"
        return DEFAULT_MODEL
    # Fallback: strip a trailing "-<serial>" suffix if present.
    if "-" in name:
        base, _, suffix = name.rpartition("-")
        if base and suffix.isdigit():
            return base
    return DEFAULT_MODEL


def _derive_serial(device: dict | None, device_name: str | None) -> str:
    serial = ((device or {}).get("serial") or "").strip()
    if serial:
        return serial
    name = (device_name or "").strip()
    if "-" in name:
        suffix = name.rsplit("-", 1)[-1].strip()
        if suffix:
            return suffix
    return ""


def _derive_firmware(device: dict | None) -> str:
    fw = ((device or {}).get("firmware") or "").strip()
    if fw[:1] in ("v", "V"):
        fw = fw[1:]
    return fw


def _plausible_time(t) -> float | None:
    """``t`` as float if it is a believable Unix time, else None."""
    return float(t) if _plausible_unix(t) else None


def _unix_to_gps(t) -> float | None:
    """Unix time -> GPS time, the time base of E57 ``dateTimeValue``."""
    return None if t is None else float(t) - GPS_TO_UNIX_OFFSET


def _resolve_metadata(raw_dir: str = "raw", seq: int | None = None,
                      scan: int | None = None,
                      name: str | None = None) -> dict:
    try:
        items = colour.inventory_raw(raw_dir)
    except OSError:
        items = []

    scan_arg = int(scan) if scan is not None else None

    # If only a scan entry id was supplied, infer the sequence from it.
    if seq is None and scan_arg is not None:
        for it in items:
            if it.get("entry_id") == scan_arg:
                seq = it.get("sequence")
                break
    if seq is None:
        raise ValueError("seq is required (could not infer it from scan entry)")
    seq = int(seq)

    seq_path = os.path.join(raw_dir, f"datasequence_{seq}.proto")
    seq_meta = {}
    if os.path.exists(seq_path):
        try:
            seq_meta = colour.parse_datasequence_proto(seq_path)
        except Exception:
            seq_meta = {}
    extras = _parse_sequence_extras(seq_path) if os.path.exists(seq_path) else {}
    device = seq_meta.get("device") or {}
    device_name = (device.get("name") or "").strip()
    setup = seq_meta.get("setup")
    hardware = extras.get("hardware") or DEFAULT_HARDWARE
    firmware = _derive_firmware(device)
    serial = _derive_serial(device, device_name)
    model = _derive_model(device_name)

    # --- scan entry -------------------------------------------------------
    scan_items = [it for it in items
                  if it.get("sequence") == seq and it.get("kind") == "scan"]
    scan_item = None
    if scan_items:
        if scan_arg is not None:
            matches = [it for it in scan_items if it.get("entry_id") == scan_arg]
            if not matches:
                raise ValueError(
                    f"no scan entry {scan_arg} for sequence {seq} in {raw_dir!r} "
                    f"(available: {[it.get('entry_id') for it in scan_items]})"
                )
            scan_item = matches[0]
        else:
            # Prefer a timestamped candidate; there is normally one scan per
            # sequence in BLK360 captures.
            scan_item = next((it for it in scan_items if it.get("timestamp") is not None),
                             scan_items[0])
    elif scan_arg is not None:
        # A scan arg can refer to a proto that colour didn't classify as scan
        # (e.g. a nonstandard kind id); inspect it directly if present.
        direct = os.path.join(raw_dir, f"dataentry_{scan_arg}.proto")
        if os.path.exists(direct):
            try:
                meta = core.parse_dataentry_proto(direct)
            except Exception:
                meta = {}
            if meta.get("seq") == seq:
                scan_item = {
                    "entry_id": meta.get("scan"),
                    "sequence": meta.get("seq"),
                    "timestamp": meta.get("timestamp"),
                    "kind": "scan",
                    "kind_id": meta.get("f1"),
                    "subtype": meta.get("f2"),
                }

    scan_entry = scan_item.get("entry_id") if scan_item else scan_arg
    scan_timestamp = scan_item.get("timestamp") if scan_item else None
    scan_timestamp_unix = _plausible_time(scan_timestamp)

    # --- acquisition timestamps ------------------------------------------
    # The datasequence f2/f3 timestamps, converted to GPS time, match the
    # reference E57 acquisition start/end exactly; fall back to the scan
    # dataentry timestamp.  start/end are Unix time here.
    start = _plausible_time(extras.get("start_unix"))
    end = _plausible_time(extras.get("end_unix"))
    source = "sequence" if (start is not None or end is not None) else None
    if start is not None and end is not None and end < start:
        end = None
    if start is None and end is not None:
        start = end - DEFAULT_DURATION_S
    if end is None and start is not None:
        end = start + DEFAULT_DURATION_S
    if start is None and end is None and scan_timestamp_unix is not None:
        start = scan_timestamp_unix
        end = start + DEFAULT_DURATION_S
        source = "scan"
    acquisition_duration = (end - start) if (start is not None and end is not None) else None

    # --- IMU entry --------------------------------------------------------
    imu_items = [it for it in items
                 if it.get("sequence") == seq and _is_imu_item(it)]
    if len(imu_items) > 1 and scan_timestamp is not None:
        before = [it for it in imu_items
                  if it.get("timestamp") is not None
                  and it.get("timestamp") <= scan_timestamp]
        if before:
            imu_items = sorted(before, key=lambda it: (it.get("timestamp"), it.get("entry_id")))

    imu = None
    imu_entry = None
    if imu_items:
        # Prefer the most recent IMU entry at/before the scan (last in order).
        imu_item = sorted(imu_items, key=lambda it: (it.get("entry_id") or 0))[-1]
        imu_entry = imu_item.get("entry_id")
        try:
            parsed = _parse_imu_proto(_item_proto_path(raw_dir, imu_item))
        except Exception:
            parsed = {}
        imu_bin_path = os.path.join(raw_dir, f"dataentry_{imu_entry}.bin")
        imu_bin = _parse_imu_bin(imu_bin_path)
        fit = _fit_imu(imu_bin["stations"]) if imu_bin["stations"] else None
        quality = _imu_quality(imu_bin["stations"], imu_bin["rawSamples"])
        tilt_x = parsed.get("tiltX")
        tilt_y = parsed.get("tiltY")
        if tilt_x is not None and tilt_y is not None:
            tx, ty = float(tilt_x), float(tilt_y)
            gx, gy, gz = gravity_up(tx, ty)
            qw, qx, qy, qz = pose_quaternion(tx, ty)
            imu = {
                "entry_id": parsed.get("entry_id", imu_entry),
                "sequence": parsed.get("sequence", seq),
                "timestamp": parsed.get("timestamp", imu_item.get("timestamp")),
                "tiltX": tx,
                "tiltY": ty,
                "tiltDegrees": math.degrees(math.hypot(tx, ty)),
                "gravityUp": {"x": gx, "y": gy, "z": gz},
                "poseRotation": {"w": qw, "x": qx, "y": qy, "z": qz},
                "fit": fit,
                "stations": [
                    {k: v for k, v in st.items() if k != "rawSamples"}
                    | {"magX": (sum(s.get("magX", 0.0) for s in st["rawSamples"]) /
                                max(1, len(st["rawSamples"]))),
                       "magY": (sum(s.get("magY", 0.0) for s in st["rawSamples"]) /
                                max(1, len(st["rawSamples"]))),
                       "magZ": (sum(s.get("magZ", 0.0) for s in st["rawSamples"]) /
                                max(1, len(st["rawSamples"])))}
                    for st in imu_bin["stations"]
                ],
                "rawSamples": imu_bin["rawSamples"],
                "quality": quality,
            }

    if imu is not None:
        pose_rotation = dict(imu["poseRotation"])
    else:
        pose_rotation = {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}

    if name is None:
        if scan_entry is not None:
            scan_name = f"BLK360 seq {seq} scan {scan_entry}"
        else:
            scan_name = f"BLK360 seq {seq}"
        if start is not None:
            try:
                import datetime
                dt = datetime.datetime.fromtimestamp(
                    float(start), tz=datetime.timezone.utc)
                scan_name += " — " + dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            except Exception:
                pass
    else:
        scan_name = str(name)

    return {
        "raw_dir": raw_dir,
        "sequence": seq,
        "seq": seq,
        "scan": scan_entry,
        "scan_entry": scan_entry,
        "scan_file": scan_item.get("file") if scan_item else None,
        "scan_timestamp": scan_timestamp,
        "scan_timestamp_unix": scan_timestamp_unix,
        "setup": setup,
        "device": {
            "name": device_name,
            "serial": device.get("serial") or "",
            "firmware": device.get("firmware") or "",
            "kernel": device.get("kernel") or "",
            "hardware": hardware,
        },
        "device_name": device_name,
        "serial": serial,
        "firmware": firmware,
        "hardware": hardware,
        "model": model,
        "sensor": {
            "model": model,
            "serialNumber": serial,
            "firmwareVersion": firmware,
            "hardwareVersion": hardware,
        },
        "name": scan_name,
        "scanName": scan_name,
        # E57 time base (GPS seconds); the *Unix keys are the same instants.
        "acquisitionStart": _unix_to_gps(start),
        "acquisitionEnd": _unix_to_gps(end),
        "acquisitionStartUnix": start,
        "acquisitionEndUnix": end,
        "acquisitionDuration": acquisition_duration,
        "acquisitionSource": source,
        "imu_entry": imu_entry,
        "imu": imu,
        "imu_quality": (imu.get("quality") if imu else None),
        "poseRotation": pose_rotation,
    }


def inspect_raw_metadata(raw_dir: str = "raw", seq: int | None = None,
                         scan: int | None = None,
                         name: str | None = None) -> dict:
    """Return the raw capture metadata summary used by :func:`build_e57_template`.

    Parameters
    ----------
    raw_dir : str
        Directory with ``dataentry_*.proto`` and ``datasequence_*.proto``.
    seq : int or None
        Capture sequence number.  Can be inferred from ``scan`` when omitted.
    scan : int or None
        Scan ``entry_id`` (e.g. 1771 for seq 24).  Optional if the sequence
        has a single scan entry.
    name : str or None
        Optional E57 scan name override (default ``BLK360 seq <seq> scan <scan>``).

    Returns
    -------
    dict
        Device/sensor fields, acquisition start/end (GPS time as in E57, and
        Unix time under ``...Unix`` keys), parsed
        IMU tilt and derived gravity/pose quaternion, plus the resolved entry
        ids and setup name.
    """
    return _resolve_metadata(raw_dir=raw_dir, seq=seq, scan=scan, name=name)


# ---------------------------------------------------------------------------
# XML template construction
# ---------------------------------------------------------------------------


def _find_direct(parent: ET.Element, local: str):
    for ch in parent:
        if _local(ch.tag) == local:
            return ch
    return None


def _ensure_direct(parent: ET.Element, local: str, typ: str | None = None):
    el = _find_direct(parent, local)
    if el is None:
        el = ET.SubElement(parent, _e57(local))
        if typ:
            el.set("type", typ)
    elif typ and "type" not in el.attrib:
        el.set("type", typ)
    return el


def _set_text(parent: ET.Element, local: str, value: str, typ: str | None = None):
    el = _ensure_direct(parent, local, typ)
    el.text = value
    return el


def _make_structure(parent: ET.Element, local: str, typ: str = "Structure",
                    namespace: str | None = None):
    tag = f"{{{namespace}}}{local}" if namespace else _e57(local)
    el = ET.SubElement(parent, tag)
    el.set("type", typ)
    return el


def _add_string(parent: ET.Element, local: str, value: str, typ: str = "String"):
    el = ET.SubElement(parent, _e57(local))
    el.set("type", typ)
    el.text = value
    return el


def _add_float(parent: ET.Element, local: str, value: float):
    el = ET.SubElement(parent, _e57(local))
    el.set("type", "Float")
    el.text = repr(float(value))
    return el


def _add_integer(parent: ET.Element, local: str, value: int,
                 minimum=None, maximum=None):
    el = ET.SubElement(parent, _e57(local))
    el.set("type", "Integer")
    if minimum is not None:
        el.set("minimum", str(int(minimum)))
    if maximum is not None:
        el.set("maximum", str(int(maximum)))
    el.text = str(int(value))
    return el


def _make_vector(parent: ET.Element, local: str, *,
                 namespace: str | None = None):
    tag = f"{{{namespace}}}{local}" if namespace else _e57(local)
    el = ET.SubElement(parent, tag)
    el.set("type", "Vector")
    el.set("allowHeterogeneousChildren", "1")
    return el


def _vector_child(parent: ET.Element):
    el = ET.SubElement(parent, _e57("vectorChild"))
    el.set("type", "Structure")
    return el


def _int_bounds(v):
    return min(int(v), 0), max(int(v), 1 << 62)


def _insert_before(parent: ET.Element, child: ET.Element, before_local: str):
    for i, ch in enumerate(list(parent)):
        if _local(ch.tag) == before_local:
            parent.insert(i, child)
            return child
    parent.append(child)
    return child


def _make_timestamp_structure(parent: ET.Element, local: str, value: float | None,
                              before_local: str | None = None):
    el = ET.Element(_e57(local))
    el.set("type", "Structure")
    dt = ET.SubElement(el, _e57("dateTimeValue"))
    dt.set("type", "Float")
    if value is not None:
        dt.text = repr(float(value))
    clock = ET.SubElement(el, _e57("isAtomicClockReferenced"))
    clock.set("type", "Integer")
    if before_local is not None:
        _insert_before(parent, el, before_local)
    else:
        parent.append(el)
    return el


def _serialize_xml(root: ET.Element) -> bytes:
    ET.register_namespace("", E57_NS)
    ET.register_namespace("blk360", BLK360_NS)
    xml_bytes = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
    # Match the vendor/e57write style for String elements and declaration.
    import re
    xml_bytes = re.sub(
        rb'(<[\w:.-]+ type="String">)([^<]+)(</[\w:.-]+>)',
        rb"\1<![CDATA[\2]]>\3", xml_bytes,
    )
    xml_bytes = xml_bytes.replace(
        b"<?xml version='1.0' encoding='UTF-8'?>",
        b'<?xml version="1.0" encoding="UTF-8"?>',
    )
    xml_bytes = xml_bytes.replace(b" />", b"/>")
    if not xml_bytes.endswith(b"\n"):
        xml_bytes += b"\n"
    return xml_bytes


def _add_colour_extension(vc: ET.Element, info: dict, *, seq: int,
                          points_total: int):
    info = info or {}
    el = _make_structure(vc, "colour", "Structure", namespace=BLK360_NS)
    _add_string(el, "description",
                "Photo colour blend summary: overlap gains, neutral estimate "
                "and per-position visibility used to colour this scan.")
    _add_integer(el, "blended", int(bool(info.get("blended", True))))
    _add_integer(el, "colourCorrected",
                 int(bool(info.get("colour_corrected", True))))
    _add_integer(el, "sequenceNumber", int(seq))
    pc = int(info.get("coloured", info.get("points_coloured", 0)))
    pt = int(info.get("points_total", points_total))
    _add_integer(el, "pointsColoured", pc)
    _add_integer(el, "pointsTotal", pt)
    _add_integer(el, "photoPairs", int(info.get("photo_pairs", 0)))
    seam = info.get("seam_metric") or {}
    before = info.get("median_pair_offset_before") or {
        "r": float(seam.get("mean_abs_delta_boundary", 0.0)),
        "g": float(seam.get("mean_abs_delta_boundary", 0.0)),
        "b": float(seam.get("mean_abs_delta_boundary", 0.0)),
    }
    after = info.get("median_pair_offset_after") or {
        "r": float(seam.get("mean_abs_delta_same", 0.0)),
        "g": float(seam.get("mean_abs_delta_same", 0.0)),
        "b": float(seam.get("mean_abs_delta_same", 0.0)),
    }
    for name, vals in (("medianPairOffsetBeforeGains", before),
                       ("medianPairOffsetAfterGains", after)):
        st = _make_structure(el, name, "Structure")
        for ch in ("r", "g", "b"):
            _add_float(st, ch, float(vals.get(ch, 0.0)))
    neutral = info.get("neutral_used") or [1.0, 1.0, 1.0]
    _add_float(el, "neutralGainR", float(neutral[0]))
    _add_float(el, "neutralGainB", float(neutral[2]))
    _add_float(el, "neutralGreyClusterShare",
               float(info.get("neutral_grey_cluster_share", 0.0)))
    _add_float(el, "neutralStrength",
               float(info.get("neutral_strength", 0.0)))
    _add_float(el, "scanBrightnessScale",
               float(info.get("scan_brightness_scale", info.get("scale", 1.0))))
    positions = _make_vector(el, "positions")
    for pos in info.get("positions", []):
        ch = _vector_child(positions)
        _add_integer(ch, "camId", int(pos.get("cam_id", 0)))
        _add_float(ch, "azimuth", float(pos.get("azimuth", 0.0)))
        g = pos.get("gain", [1.0, 1.0, 1.0])
        _add_float(ch, "gainR", float(g[0] if len(g) > 0 else 1.0))
        _add_float(ch, "gainG", float(g[1] if len(g) > 1 else 1.0))
        _add_float(ch, "gainB", float(g[2] if len(g) > 2 else 1.0))
        _add_float(ch, "whiteBalanceR", float(pos.get("white_balance_r", 1.0)))
        _add_float(ch, "whiteBalanceB", float(pos.get("white_balance_b", 1.0)))
        _add_integer(ch, "visiblePoints", int(pos.get("visible_points", 0)))
    return el


def _add_thermal_extension(vc: ET.Element, info: dict, *, seq: int,
                           points_total: int):
    info = info or {}
    el = _make_structure(vc, "thermal", "Structure", namespace=BLK360_NS)
    _add_string(el, "description",
                "Relative thermal colours. RGB = IR value of FLIR Lepton "
                "frames mapped linearly from rawLow to rawHigh through "
                "black-purple-red-orange-yellow-white; grey = not seen.")
    _add_string(el, "encoding",
                "Raw values are Lepton T-Linear centi-Kelvin.")
    _add_string(el, "displayFormula", "degC = value / 100 - 273.15")
    if info.get("scene_emissivity") is not None:
        _add_float(el, "sceneEmissivity", float(info["scene_emissivity"]))
    raw_low = float(info.get("raw_low", 36067.0))
    raw_high = float(info.get("raw_high", 47296.0))
    _add_float(el, "displayLowC", raw_low / 100.0 - 273.15)
    _add_float(el, "displayHighC", raw_high / 100.0 - 273.15)
    _add_integer(el, "sequenceNumber", int(seq))
    _add_integer(el, "frames", int(info.get("frames", 0)))
    _add_float(el, "rawLow", raw_low)
    _add_float(el, "rawHigh", raw_high)
    _add_integer(el, "pointsColoured", int(info.get("coloured", 0)))
    _add_integer(el, "pointsTotal", int(info.get("points_total", points_total)))
    noi = info.get("no_ir_colour") or list(colour.NO_IR_RGB)
    st = _make_structure(el, "noIrColour", "Structure")
    _add_integer(st, "r", int(noi[0]))
    _add_integer(st, "g", int(noi[1]))
    _add_integer(st, "b", int(noi[2]))
    return el


def _add_imu_extension(vc: ET.Element, meta: dict, imu: dict):
    el = _make_structure(vc, "imu", "Structure", namespace=BLK360_NS)
    _add_string(el, "description", DEFAULT_IMU_DESCRIPTION)
    _add_integer(el, "sequenceNumber", int(meta["sequence"]))
    _add_integer(el, "imuEntry", int(imu["entry_id"]))
    if imu.get("timestamp") is not None:
        _add_integer(el, "timestamp", int(imu["timestamp"]))
    _add_float(el, "tiltX", imu["tiltX"])
    _add_float(el, "tiltY", imu["tiltY"])
    _add_float(el, "tiltDegrees", imu["tiltDegrees"])
    grav = _make_structure(el, "gravityUp", "Structure")
    g = imu["gravityUp"]
    _add_float(grav, "x", g["x"])
    _add_float(grav, "y", g["y"])
    _add_float(grav, "z", g["z"])
    fit = imu.get("fit")
    if fit:
        ft = _make_structure(el, "fit", "Structure")
        for key, label in (("biasX", "biasX"), ("biasY", "biasY"),
                           ("gravityMagnitude", "gravityMagnitude"),
                           ("rms", "rms"), ("tiltX", "tiltX"),
                           ("tiltY", "tiltY")):
            _add_float(ft, label, float(fit.get(key, 0.0)))
    stations = _make_vector(el, "stations")
    for idx, st in enumerate(imu.get("stations", [])):
        ch = _vector_child(stations)
        _add_integer(ch, "index", idx, *_int_bounds(idx))
        _add_float(ch, "headAngle", float(st.get("headAngle", 0.0)))
        ns = int(st.get("nSamples", 0))
        _add_integer(ch, "nSamples", ns, *_int_bounds(ns))
        for k in ("accX", "accY", "accZ"):
            _add_float(ch, k, float(st.get(k, 0.0)))
        for k in ("accSdX", "accSdY", "accSdZ", "gyroZ", "gyroSdZ"):
            _add_float(ch, k, float(st.get(k, 0.0)))
        for k in ("magX", "magY", "magZ"):
            _add_float(ch, k, float(st.get(k, 0.0)))
    raw = _make_vector(el, "rawSamples")
    for idx, sample in enumerate(imu.get("rawSamples", [])):
        ch = _vector_child(raw)
        st_idx = int(sample.get("station", 0))
        _add_integer(ch, "station", st_idx, *_int_bounds(st_idx))
        pc = int(sample.get("packetCounter", 0))
        sf = int(sample.get("sampleTimeFine", 0))
        _add_integer(ch, "packetCounter", pc, *_int_bounds(pc))
        _add_integer(ch, "sampleTimeFine", sf, *_int_bounds(sf))
        for k in ("accX", "accY", "accZ", "gyrX", "gyrY", "gyrZ",
                  "magX", "magY", "magZ"):
            _add_float(ch, k, float(sample.get(k, 0.0)))
    return el


def build_e57_template(raw_dir: str = "raw", seq: int | None = None,
                       scan: int | None = None,
                       name: str | None = None, *,
                       colour_info: dict | None = None,
                       thermal_info: dict | None = None,
                       points_total: int | None = None) -> bytes:
    """Build an E57 XML template (UTF-8 bytes) carrying raw capture metadata.

    Starts from :func:`blk360tool.e57write.default_xml_template` and fills in
    the scan name, sensor model/serial/firmware/hardware, acquisition
    start/end timestamps, pose rotation from IMU tilt, the full
    ``blk360:imu`` structure (fit/stations/rawSamples), and optional
    ``blk360:colour`` / ``blk360:thermal`` metadata extensions.
    """
    meta = _resolve_metadata(raw_dir=raw_dir, seq=seq, scan=scan, name=name)

    root = ET.fromstring(default_xml_template())
    ET.register_namespace("", E57_NS)
    ET.register_namespace("blk360", BLK360_NS)

    # Find the single data3D/vectorChild.
    vc = None
    for el in root.iter():
        if _local(el.tag) == "vectorChild":
            vc = el
            break
    if vc is None:
        raise ValueError("default E57 XML template has no vectorChild")

    # Scan name.
    _set_text(vc, "name", meta["name"], typ="String")

    # Pose rotation (w, x, y, z).  Keep translation as in the default template.
    pose = _ensure_direct(vc, "pose", "Structure")
    rotation = _ensure_direct(pose, "rotation", "Structure")
    rot = meta["poseRotation"]
    _set_text(rotation, "w", repr(float(rot["w"])), "Float")
    _set_text(rotation, "x", repr(float(rot["x"])), "Float")
    _set_text(rotation, "y", repr(float(rot["y"])), "Float")
    rz = float(rot.get("z", 0.0))
    _set_text(rotation, "z", "0" if rz == 0.0 else repr(rz), "Float")

    # Acquisition start/end (inserted before points, matching vendor order).
    _make_timestamp_structure(vc, "acquisitionStart",
                              meta.get("acquisitionStart"),
                              before_local="points")
    _make_timestamp_structure(vc, "acquisitionEnd",
                              meta.get("acquisitionEnd"),
                              before_local="points")

    # Sensor identity fields (after points, before custom extension elements).
    sensor_strings = (
        ("sensorModel", meta["model"]),
        ("sensorSerialNumber", meta["serial"]),
        ("sensorFirmwareVersion", meta["firmware"]),
        ("sensorHardwareVersion", meta["hardware"]),
    )
    for local, value in sensor_strings:
        el = _find_direct(vc, local)
        if el is None:
            el = _add_string(vc, local, value, "String")
        else:
            el.text = value

    # Custom blk360:imu extension (only when an IMU entry was found/parsed).
    imu = meta.get("imu")
    if imu is not None:
        _add_imu_extension(vc, meta, imu)

    # Optional colour / thermal processing metadata extensions.
    if colour_info:
        _add_colour_extension(vc, colour_info, seq=int(meta["sequence"]),
                              points_total=int(points_total or
                                               colour_info.get("points_total", 0)))
    if thermal_info:
        _add_thermal_extension(vc, thermal_info, seq=int(meta["sequence"]),
                               points_total=int(points_total or
                                                thermal_info.get("points_total", 0)))

    return _serialize_xml(root)


__all__ = [
    "build_e57_template",
    "gravity_up",
    "pose_quaternion",
    "inspect_raw_metadata",
    "GPS_TO_UNIX_OFFSET",
    "DEFAULT_DURATION_S",
    "E57_NS",
    "BLK360_NS",
]
