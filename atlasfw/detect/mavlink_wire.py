"""A minimal, dependency-free MAVLink v1/v2 frame decoder.

Detection only needs a handful of messages, and only needs to READ them. A
small decoder here means the detector runs on a bare companion computer with
nothing installed, and -- more importantly -- that there is no code path in
detection that can transmit. pymavlink and MAVSDK both can.

Frames are CRC-checked with each message's CRC_EXTRA seed, so line noise or a
non-MAVLink stream on the same port cannot be mistaken for a vehicle.

Decoded messages:
    HEARTBEAT            (0)   who is on the link and what they are
    SYS_STATUS           (1)   which onboard sensors the autopilot reports
    GLOBAL_POSITION_INT  (33)  where the vehicle is (for the operator's sanity check)
    DISTANCE_SENSOR      (132) a rangefinder is publishing
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

STX_V1 = 0xFE
STX_V2 = 0xFD
IFLAG_SIGNED = 0x01

# msgid -> (CRC_EXTRA, full payload length, struct format, field names)
MESSAGES: dict[int, tuple[int, int, str, tuple[str, ...]]] = {
    0: (50, 9, "<IBBBBB",
        ("custom_mode", "type", "autopilot", "base_mode", "system_status", "mavlink_version")),
    1: (124, 43, "<IIIHHhHHHHHHbIII",
        ("present", "enabled", "health", "load", "voltage_battery", "current_battery",
         "drop_rate_comm", "errors_comm", "errors_count1", "errors_count2",
         "errors_count3", "errors_count4", "battery_remaining",
         "present_extended", "enabled_extended", "health_extended")),
    33: (104, 28, "<IiiiihhhH",
         ("time_boot_ms", "lat", "lon", "alt", "relative_alt", "vx", "vy", "vz", "hdg")),
    132: (85, 39, "<IHHHBBBBff4fB",
          ("time_boot_ms", "min_distance", "max_distance", "current_distance", "type", "id",
           "orientation", "covariance", "horizontal_fov", "vertical_fov",
           "q0", "q1", "q2", "q3", "signal_quality")),
}
# DISTANCE_SENSOR's tail is an extension; its exact layout varies by dialect
# revision, so only the leading fields are trusted (see decode()).
_DISTANCE_CORE = struct.Struct("<IHHHBBBB")

MSG_NAMES = {0: "HEARTBEAT", 1: "SYS_STATUS", 33: "GLOBAL_POSITION_INT", 132: "DISTANCE_SENSOR"}


def x25_crc(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/MCRF4XX as used by MAVLink."""
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


@dataclass
class Message:
    msgid: int
    sysid: int
    compid: int
    fields: dict[str, Any] = field(default_factory=dict)
    version: int = 2

    @property
    def name(self) -> str:
        return MSG_NAMES.get(self.msgid, f"MSG_{self.msgid}")


def decode(msgid: int, payload: bytes) -> dict[str, Any] | None:
    spec = MESSAGES.get(msgid)
    if spec is None:
        return None
    _, length, fmt, names = spec
    # MAVLink 2 strips trailing zero bytes; restore them before unpacking.
    padded = payload.ljust(length, b"\x00")[:length]
    if msgid == 132:
        values = _DISTANCE_CORE.unpack_from(padded)
        return dict(zip(names[:8], values))
    return dict(zip(names, struct.unpack(fmt, padded)))


class FrameParser:
    """Incremental parser: feed bytes, get validated messages.

    Unknown message ids are skipped after their length is consumed (their CRC
    cannot be checked without the seed, so they are never surfaced). Bytes
    that do not form a valid frame are discarded one at a time until the
    stream resynchronises.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self.crc_errors = 0
        self.frames_seen = 0

    def feed(self, data: bytes) -> list[Message]:
        self._buf.extend(data)
        out: list[Message] = []
        while True:
            msg, consumed = self._parse_one()
            if consumed == 0:
                break
            del self._buf[:consumed]
            if msg is not None:
                out.append(msg)
        return out

    def _parse_one(self) -> tuple[Message | None, int]:
        buf = self._buf
        # Skip to the next start-of-frame byte.
        start = 0
        while start < len(buf) and buf[start] not in (STX_V1, STX_V2):
            start += 1
        if start:
            return None, start
        if len(buf) < 2:
            return None, 0
        plen = buf[1]
        if buf[0] == STX_V2:
            if len(buf) < 10:
                return None, 0
            iflags = buf[2]
            total = 10 + plen + 2 + (13 if iflags & IFLAG_SIGNED else 0)
            if len(buf) < total:
                return None, 0
            seq_sys_comp = buf[4:7]
            msgid = buf[7] | (buf[8] << 8) | (buf[9] << 16)
            header, payload = bytes(buf[1:10]), bytes(buf[10:10 + plen])
            crc_rx = buf[10 + plen] | (buf[11 + plen] << 8)
            version = 2
        else:
            if len(buf) < 6:
                return None, 0
            total = 6 + plen + 2
            if len(buf) < total:
                return None, 0
            seq_sys_comp = buf[2:5]
            msgid = buf[5]
            header, payload = bytes(buf[1:6]), bytes(buf[6:6 + plen])
            crc_rx = buf[6 + plen] | (buf[7 + plen] << 8)
            version = 1

        spec = MESSAGES.get(msgid)
        if spec is None:
            # Can't validate; consume the frame and move on.
            self.frames_seen += 1
            return None, total
        if x25_crc(bytes([spec[0]]), x25_crc(header + payload)) != crc_rx:
            # Not a valid frame here: drop this STX byte and resync.
            self.crc_errors += 1
            return None, 1
        self.frames_seen += 1
        fields = decode(msgid, payload) or {}
        return Message(msgid, seq_sys_comp[1], seq_sys_comp[2], fields, version), total


def encode_v2(msgid: int, sysid: int, compid: int, values: dict[str, Any], seq: int = 0) -> bytes:
    """Build a MAVLink 2 frame. Used by tests and the offline demo, never by detection."""
    crc_extra, length, fmt, names = MESSAGES[msgid]
    if msgid == 132:
        payload = _DISTANCE_CORE.pack(*[values.get(n, 0) for n in names[:8]])
    else:
        payload = struct.pack(fmt, *[values.get(n, 0) for n in names])
    payload = payload.rstrip(b"\x00") or b"\x00"
    header = bytes([len(payload), 0, 0, seq & 0xFF, sysid, compid,
                    msgid & 0xFF, (msgid >> 8) & 0xFF, (msgid >> 16) & 0xFF])
    crc = x25_crc(bytes([crc_extra]), x25_crc(header + payload))
    return bytes([STX_V2]) + header + payload + struct.pack("<H", crc)
