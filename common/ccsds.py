"""CCSDS 133.0-B-2 Space Packet framing, parsing, and hex formatting utilities.

Primary Header (6 bytes, big-endian):
  - Bits  0..2  (3b): Packet Version Number (0 = Version 1)
  - Bit   3     (1b): Packet Type (0 = TM Telemetry, 1 = TC Telecommand)
  - Bit   4     (1b): Secondary Header Flag (1 = present)
  - Bits  5..15 (11b): Application Process Identifier (APID)
  - Bits 16..17 (2b): Sequence Flags (00 cont, 01 first, 10 last, 11 standalone)
  - Bits 18..31 (14b): Packet Sequence Count (modulo 16384)
  - Bits 32..47 (16b): Packet Data Length = (total octets in Data Field) - 1

Secondary Header (28 bytes, big-endian, optional when sec_hdr_flag == 1):
  - float64 timestamp_s     (8B): UTC UNIX epoch timestamp of burst capture
  - float32 elevation_deg   (4B): Topocentric elevation angle (degrees)
  - float32 azimuth_deg     (4B): Topocentric azimuth angle (degrees)
  - float32 doppler_hz      (4B): Computed carrier Doppler shift (Hz)
  - float32 slant_range_km  (4B): Satellite-to-station slant range (km)
  - uint16  num_iq_samples  (2B): Number of complex I/Q pairs in payload
  - uint8   nominal_mod_id  (1B): Scheduled ACM modulation index (0..3)
  - uint8   sat_id          (1B): Catalog satellite ID (1=NOAA-19, 2=ISS, 3=Meteor-M2)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

PRIMARY_HEADER_SIZE = 6
SECONDARY_HEADER_SIZE = 28
PRIMARY_HEADER_FMT = "!HHH"
SECONDARY_HEADER_FMT = "!dffffHBB"

MODULATION_CLASSES: List[str] = ["BPSK", "QPSK", "8PSK", "16-APSK"]
MOD_NAME_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(MODULATION_CLASSES)}

SATELLITE_APIDS: Dict[str, int] = {
    "NOAA-19": 0x101,
    "ISS": 0x201,
    "Meteor-M2": 0x301,
}
APID_TO_SATELLITE: Dict[int, str] = {v: k for k, v in SATELLITE_APIDS.items()}

SAT_NAME_TO_ID: Dict[str, int] = {
    "NOAA-19": 1,
    "ISS": 2,
    "Meteor-M2": 3,
}
SAT_ID_TO_NAME: Dict[int, str] = {v: k for k, v in SAT_NAME_TO_ID.items()}

SEQ_FLAG_LABELS: Dict[int, str] = {
    0: "Continuation (00)",
    1: "First Segment (01)",
    2: "Last Segment (10)",
    3: "Unsegmented (11)",
}


class CCSDSValidationError(ValueError):
    """Raised when a CCSDS 133.0-B-2 Space Packet fails structural validation."""


@dataclass(frozen=True)
class CCSDSPrimaryHeader:
    version: int
    pkt_type: int
    sec_hdr_flag: int
    apid: int
    seq_flags: int
    seq_count: int
    pkt_data_len: int

    @property
    def data_field_length(self) -> int:
        return self.pkt_data_len + 1

    @property
    def total_packet_length(self) -> int:
        return PRIMARY_HEADER_SIZE + self.data_field_length

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": self.version,
            "version_label": f"{self.version} (CCSDS v1)" if self.version == 0 else str(self.version),
            "pkt_type": self.pkt_type,
            "pkt_type_label": "TM (Telemetry)" if self.pkt_type == 0 else "TC (Telecommand)",
            "sec_hdr_flag": self.sec_hdr_flag,
            "apid": self.apid,
            "apid_hex": f"0x{self.apid:03X}",
            "satellite": APID_TO_SATELLITE.get(self.apid, f"UNKNOWN (0x{self.apid:03X})"),
            "seq_flags": self.seq_flags,
            "seq_flags_label": SEQ_FLAG_LABELS.get(self.seq_flags, str(self.seq_flags)),
            "seq_count": self.seq_count,
            "pkt_data_len": self.pkt_data_len,
            "data_field_bytes": self.data_field_length,
            "total_bytes": self.total_packet_length,
        }


@dataclass(frozen=True)
class CCSDSSecondaryHeader:
    timestamp_s: float
    elevation_deg: float
    azimuth_deg: float
    doppler_hz: float
    slant_range_km: float
    num_iq_samples: int
    nominal_mod_id: int
    sat_id: int

    @property
    def nominal_modulation(self) -> str:
        if 0 <= self.nominal_mod_id < len(MODULATION_CLASSES):
            return MODULATION_CLASSES[self.nominal_mod_id]
        return "UNKNOWN"

    @property
    def satellite_name(self) -> str:
        return SAT_ID_TO_NAME.get(self.sat_id, f"SAT-{self.sat_id}")

    def to_dict(self) -> Dict[str, object]:
        return {
            "timestamp_s": self.timestamp_s,
            "elevation_deg": round(self.elevation_deg, 3),
            "azimuth_deg": round(self.azimuth_deg, 3),
            "doppler_hz": round(self.doppler_hz, 2),
            "slant_range_km": round(self.slant_range_km, 2),
            "num_iq_samples": self.num_iq_samples,
            "nominal_mod_id": self.nominal_mod_id,
            "nominal_modulation": self.nominal_modulation,
            "sat_id": self.sat_id,
            "satellite_name": self.satellite_name,
        }


@dataclass(frozen=True)
class CCSDSPacket:
    primary: CCSDSPrimaryHeader
    secondary: Optional[CCSDSSecondaryHeader]
    iq_samples: np.ndarray  # complex64 array of shape (N,)
    raw_bytes: bytes


def pack_primary_header(
    apid: int,
    seq_count: int,
    data_field_length: int,
    version: int = 0,
    pkt_type: int = 0,
    sec_hdr_flag: int = 1,
    seq_flags: int = 3,
) -> bytes:
    """Encode a 6-byte CCSDS 133.0-B-2 primary header."""
    if not (0 <= version <= 0x7):
        raise CCSDSValidationError(f"Invalid CCSDS version: {version}")
    if not (0 <= pkt_type <= 0x1):
        raise CCSDSValidationError(f"Invalid packet type: {pkt_type}")
    if not (0 <= sec_hdr_flag <= 0x1):
        raise CCSDSValidationError(f"Invalid secondary header flag: {sec_hdr_flag}")
    if not (0 <= apid <= 0x7FF):
        raise CCSDSValidationError(f"APID out of 11-bit range: {apid}")
    if not (0 <= seq_flags <= 0x3):
        raise CCSDSValidationError(f"Sequence flags out of 2-bit range: {seq_flags}")
    if not (1 <= data_field_length <= 65536):
        raise CCSDSValidationError(f"Data field length out of range: {data_field_length}")

    seq_count_mod = seq_count & 0x3FFF
    word0 = (version << 13) | (pkt_type << 12) | (sec_hdr_flag << 11) | apid
    word1 = (seq_flags << 14) | seq_count_mod
    pkt_data_len = data_field_length - 1
    return struct.pack(PRIMARY_HEADER_FMT, word0, word1, pkt_data_len)


def build_ccsds_burst_packet(
    iq_samples: np.ndarray,
    satellite_name: str,
    seq_count: int,
    timestamp_s: float,
    elevation_deg: float,
    azimuth_deg: float,
    doppler_hz: float,
    slant_range_km: float,
    nominal_modulation: str,
    seq_flags: int = 3,
) -> bytes:
    """Frame complex I/Q samples and orbital metadata into a CCSDS 133.0-B-2 packet."""
    iq = np.asarray(iq_samples, dtype=np.complex64).reshape(-1)
    num_samples = int(iq.size)
    if num_samples == 0 or num_samples > 4096:
        raise CCSDSValidationError(f"Unsupported I/Q sample count: {num_samples}")

    # Interleave big-endian float32 I, Q pairs for deterministic wire representation
    interleaved = np.empty(num_samples * 2, dtype=">f4")
    interleaved[0::2] = iq.real
    interleaved[1::2] = iq.imag
    payload = interleaved.tobytes()

    sat_id = SAT_NAME_TO_ID.get(satellite_name, 0)
    apid = SATELLITE_APIDS.get(satellite_name, 0x3FF)
    mod_id = MOD_NAME_TO_ID.get(nominal_modulation, 1)

    sec_hdr = struct.pack(
        SECONDARY_HEADER_FMT,
        float(timestamp_s),
        float(elevation_deg),
        float(azimuth_deg),
        float(doppler_hz),
        float(slant_range_km),
        num_samples,
        mod_id,
        sat_id,
    )

    data_field = sec_hdr + payload
    pri_hdr = pack_primary_header(
        apid=apid,
        seq_count=seq_count,
        data_field_length=len(data_field),
        version=0,
        pkt_type=0,
        sec_hdr_flag=1,
        seq_flags=seq_flags,
    )
    return pri_hdr + data_field


def parse_primary_header(raw: bytes) -> CCSDSPrimaryHeader:
    """Parse and validate the 6-byte CCSDS 133.0-B-2 primary header."""
    if len(raw) < PRIMARY_HEADER_SIZE:
        raise CCSDSValidationError(
            f"Packet too short ({len(raw)} bytes); requires at least {PRIMARY_HEADER_SIZE} bytes."
        )
    word0, word1, pkt_data_len = struct.unpack(PRIMARY_HEADER_FMT, raw[:PRIMARY_HEADER_SIZE])
    version = (word0 >> 13) & 0x7
    pkt_type = (word0 >> 12) & 0x1
    sec_hdr_flag = (word0 >> 11) & 0x1
    apid = word0 & 0x7FF
    seq_flags = (word1 >> 14) & 0x3
    seq_count = word1 & 0x3FFF

    if version != 0:
        raise CCSDSValidationError(f"Unsupported CCSDS packet version: {version} (expected 0).")

    return CCSDSPrimaryHeader(
        version=version,
        pkt_type=pkt_type,
        sec_hdr_flag=sec_hdr_flag,
        apid=apid,
        seq_flags=seq_flags,
        seq_count=seq_count,
        pkt_data_len=pkt_data_len,
    )


def parse_ccsds_burst_packet(raw: bytes) -> CCSDSPacket:
    """Parse and strictly validate a full CCSDS burst Space Packet."""
    primary = parse_primary_header(raw)
    expected_total = primary.total_packet_length
    if len(raw) != expected_total:
        raise CCSDSValidationError(
            f"Length mismatch: header declares {expected_total} bytes, got {len(raw)} bytes."
        )

    offset = PRIMARY_HEADER_SIZE
    secondary: Optional[CCSDSSecondaryHeader] = None

    if primary.sec_hdr_flag == 1:
        if len(raw) - offset < SECONDARY_HEADER_SIZE:
            raise CCSDSValidationError("Secondary header flag set, but packet too short for secondary header.")
        ts, elev, az, doppler, rng, n_samp, mod_id, sat_id = struct.unpack(
            SECONDARY_HEADER_FMT, raw[offset : offset + SECONDARY_HEADER_SIZE]
        )
        secondary = CCSDSSecondaryHeader(
            timestamp_s=ts,
            elevation_deg=elev,
            azimuth_deg=az,
            doppler_hz=doppler,
            slant_range_km=rng,
            num_iq_samples=n_samp,
            nominal_mod_id=mod_id,
            sat_id=sat_id,
        )
        offset += SECONDARY_HEADER_SIZE

    payload = raw[offset:]
    if len(payload) == 0 or (len(payload) % 8) != 0:
        raise CCSDSValidationError(
            f"Invalid I/Q payload size ({len(payload)} bytes); must be a positive multiple of 8 bytes."
        )

    interleaved = np.frombuffer(payload, dtype=">f4")
    if secondary is not None and (interleaved.size // 2) != secondary.num_iq_samples:
        raise CCSDSValidationError(
            f"Sample count mismatch: header says {secondary.num_iq_samples}, payload holds {interleaved.size // 2}."
        )

    iq = (interleaved[0::2] + 1j * interleaved[1::2]).astype(np.complex64)
    return CCSDSPacket(primary=primary, secondary=secondary, iq_samples=iq, raw_bytes=raw)


def format_hex_dump(raw: bytes, max_bytes: int = 96) -> str:
    """Format raw packet bytes as an annotated hex + ASCII dump."""
    chunk = raw[:max_bytes]
    lines: List[str] = []
    for base in range(0, len(chunk), 16):
        row = chunk[base : base + 16]
        hex_cols = " ".join(f"{b:02X}" for b in row)
        ascii_cols = "".join(chr(b) if 32 <= b < 127 else "." for b in row)
        if base == 0:
            tag = "PRI+SEC"
        elif base < PRIMARY_HEADER_SIZE + SECONDARY_HEADER_SIZE:
            tag = "SEC HDR"
        else:
            tag = "I/Q PAY"
        lines.append(f"{base:04X}  {hex_cols:<47}  |{ascii_cols:<16}|  [{tag}]")
    if len(raw) > max_bytes:
        lines.append(f"... ({len(raw) - max_bytes} additional payload bytes truncated; total {len(raw)} bytes)")
    return "\n".join(lines)
