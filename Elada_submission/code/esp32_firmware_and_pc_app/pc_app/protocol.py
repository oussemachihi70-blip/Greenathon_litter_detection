"""Binary serial protocol v1 shared with the ESP32 firmware (see docs/PROTOCOL.md).

This module has no Qt or serial dependency so it can be unit-tested on its own.
Encoders for device-side messages (READY, RESULT, ...) are included for the test suite.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import Iterator

SOF = b"\xA5\x5A"
HEADER = struct.Struct("<BHH")          # type, seq, len
HEADER_SIZE = 2 + HEADER.size           # SOF + header = 7 bytes
CRC_SIZE = 4
PROTOCOL_VERSION = 1

# PC -> ESP32
MSG_HELLO = 0x01
MSG_START = 0x02
MSG_DATA = 0x03
MSG_END = 0x04
MSG_ABORT = 0x05
# ESP32 -> PC
MSG_READY = 0x81
MSG_RECEIVING = 0x82
MSG_ACK = 0x83
MSG_PROCESSING = 0x84
MSG_RESULT = 0x85
MSG_PREVIEW = 0x86
MSG_DONE = 0x87
MSG_LOG = 0x8E
MSG_ERROR = 0x8F

MSG_NAMES = {
    MSG_HELLO: "HELLO", MSG_START: "START", MSG_DATA: "DATA", MSG_END: "END", MSG_ABORT: "ABORT",
    MSG_READY: "READY", MSG_RECEIVING: "RECEIVING", MSG_ACK: "ACK", MSG_PROCESSING: "PROCESSING",
    MSG_RESULT: "RESULT", MSG_PREVIEW: "PREVIEW", MSG_DONE: "DONE", MSG_LOG: "LOG", MSG_ERROR: "ERROR",
}

START_FLAG_PREVIEW = 0x01

ACK_OK = 0
ACK_CRC_ERROR = 1
ACK_OUT_OF_ORDER = 2

STAGE_NAMES = {
    1: "Validating JPEG",
    2: "Decoding + resizing",
    3: "Quantizing input",
    4: "Running inference",
    5: "Post-processing",
}

ERROR_NAMES = {
    1: "BAD_STATE", 2: "BAD_PAYLOAD", 3: "TOO_LARGE", 4: "NO_MEMORY", 5: "TIMEOUT",
    6: "CRC_MISMATCH", 7: "SIZE_MISMATCH", 8: "NOT_JPEG", 9: "UNSUPPORTED_JPEG",
    10: "DECODE_FAILED", 11: "BAD_DIMENSIONS", 12: "MODEL_NOT_READY", 13: "INFERENCE_FAILED",
    14: "ABORTED", 15: "INTERNAL", 16: "UNKNOWN_COMMAND",
}
ERR_ABORTED = 14

RESULT_FLAG_PROGRESSIVE = 0x01
RESULT_FLAG_GRAYSCALE = 0x02

LOG_LEVELS = {0: "DEBUG", 1: "INFO", 2: "WARNING", 3: "ERROR"}


class ProtocolError(ValueError):
    """Raised when a payload cannot be decoded."""


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


# --------------------------------------------------------------------------- framing
@dataclass(frozen=True)
class Frame:
    type: int
    seq: int
    payload: bytes

    @property
    def name(self) -> str:
        return MSG_NAMES.get(self.type, f"0x{self.type:02X}")


def encode_frame(msg_type: int, seq: int, payload: bytes = b"") -> bytes:
    if not 0 <= len(payload) <= 0xFFFF:
        raise ValueError("payload too large for one frame")
    header = HEADER.pack(msg_type & 0xFF, seq & 0xFFFF, len(payload))
    return SOF + header + payload + struct.pack("<I", crc32(header + payload))


class FrameParser:
    """Incremental parser: feed arbitrary byte chunks, get complete valid frames.

    Resynchronises after noise or corrupted frames. Bytes that are not part of a valid frame
    are collected in ``junk`` (useful to display ESP32 boot messages or crash logs).
    """

    def __init__(self, max_payload: int = 0xFFFF):
        self.max_payload = max_payload
        self._buf = bytearray()
        self.crc_errors = 0
        self.junk = bytearray()

    def reset(self) -> None:
        self._buf.clear()

    def feed(self, data: bytes) -> Iterator[Frame]:
        self._buf.extend(data)
        while True:
            start = self._buf.find(SOF)
            if start < 0:
                # keep a possible trailing 0xA5 that could start the next SOF
                keep = 1 if self._buf.endswith(SOF[:1]) else 0
                self.junk.extend(self._buf[: len(self._buf) - keep])
                del self._buf[: len(self._buf) - keep]
                return
            if start:
                self.junk.extend(self._buf[:start])
                del self._buf[:start]
            if len(self._buf) < HEADER_SIZE:
                return
            msg_type, seq, length = HEADER.unpack_from(self._buf, 2)
            if length > self.max_payload:
                self.crc_errors += 1
                del self._buf[:1]          # not a real frame start: search again
                continue
            total = HEADER_SIZE + length + CRC_SIZE
            if len(self._buf) < total:
                return
            body = bytes(self._buf[2:HEADER_SIZE + length])
            (expected,) = struct.unpack_from("<I", self._buf, HEADER_SIZE + length)
            if crc32(body) != expected:
                self.crc_errors += 1
                del self._buf[:1]
                continue
            payload = bytes(self._buf[HEADER_SIZE:HEADER_SIZE + length])
            del self._buf[:total]
            yield Frame(msg_type, seq, payload)

    def take_junk_text(self) -> str:
        """Return printable junk collected so far (boot log, ...) and clear it."""
        text = bytes(b for b in self.junk if b in (9, 10, 13) or 32 <= b < 127).decode("ascii")
        self.junk.clear()
        return text


# --------------------------------------------------------------------------- PC -> ESP payloads
START = struct.Struct("<IIfB3x")
DATA_HEADER = struct.Struct("<I")


def encode_start(jpeg_size: int, jpeg_crc: int, threshold: float = 0.0, preview: bool = False) -> bytes:
    flags = START_FLAG_PREVIEW if preview else 0
    return START.pack(jpeg_size, jpeg_crc, float(threshold), flags)


def decode_start(payload: bytes) -> tuple[int, int, float, int]:
    if len(payload) != START.size:
        raise ProtocolError("bad START payload")
    return START.unpack(payload)


def encode_data(offset: int, chunk: bytes) -> bytes:
    return DATA_HEADER.pack(offset) + chunk


def encode_end(total_size: int) -> bytes:
    return struct.pack("<I", total_size)


# --------------------------------------------------------------------------- ESP -> PC payloads
@dataclass
class DeviceInfo:
    protocol_version: int
    firmware_version: str
    model_ok: bool
    input_size: int
    input_channels: int
    grid_size: int
    cell_size: int
    num_classes: int
    input_scale: float
    input_zero_point: int
    output_scale: float
    output_zero_point: int
    default_threshold: float
    max_jpeg_bytes: int
    max_chunk: int
    arena_size: int
    arena_used: int
    psram_total: int
    psram_free: int
    heap_free: int
    status_text: str


READY = struct.Struct("<BBBBBHBBBBfififIHIIIII")


def encode_ready(info: DeviceInfo) -> bytes:
    major, minor, patch = (int(p) for p in info.firmware_version.split("."))
    return READY.pack(info.protocol_version, major, minor, patch, int(info.model_ok), info.input_size,
                      info.input_channels, info.grid_size, info.cell_size, info.num_classes,
                      info.input_scale, info.input_zero_point, info.output_scale, info.output_zero_point,
                      info.default_threshold, info.max_jpeg_bytes, info.max_chunk, info.arena_size,
                      info.arena_used, info.psram_total, info.psram_free, info.heap_free
                      ) + info.status_text.encode("utf-8")


def decode_ready(payload: bytes) -> DeviceInfo:
    if len(payload) < READY.size:
        raise ProtocolError(f"READY payload too short ({len(payload)} < {READY.size})")
    v = READY.unpack_from(payload)
    return DeviceInfo(
        protocol_version=v[0], firmware_version=f"{v[1]}.{v[2]}.{v[3]}", model_ok=bool(v[4]),
        input_size=v[5], input_channels=v[6], grid_size=v[7], cell_size=v[8], num_classes=v[9],
        input_scale=v[10], input_zero_point=v[11], output_scale=v[12], output_zero_point=v[13],
        default_threshold=v[14], max_jpeg_bytes=v[15], max_chunk=v[16], arena_size=v[17],
        arena_used=v[18], psram_total=v[19], psram_free=v[20], heap_free=v[21],
        status_text=payload[READY.size:].decode("utf-8", "replace"))


def decode_receiving(payload: bytes) -> tuple[int, int]:
    if len(payload) != 6:
        raise ProtocolError("bad RECEIVING payload")
    return struct.unpack("<IH", payload)


def encode_ack(next_offset: int, status: int = ACK_OK) -> bytes:
    return struct.pack("<IB", next_offset, status)


def decode_ack(payload: bytes) -> tuple[int, int]:
    if len(payload) != 5:
        raise ProtocolError("bad ACK payload")
    return struct.unpack("<IB", payload)


def decode_error(payload: bytes) -> tuple[int, str]:
    if len(payload) < 2:
        raise ProtocolError("bad ERROR payload")
    (code,) = struct.unpack_from("<H", payload)
    return code, payload[2:].decode("utf-8", "replace")


def encode_error(code: int, text: str) -> bytes:
    return struct.pack("<H", code) + text.encode("utf-8")


def decode_log(payload: bytes) -> tuple[int, str]:
    if not payload:
        raise ProtocolError("bad LOG payload")
    return payload[0], payload[1:].decode("utf-8", "replace")


def decode_done(payload: bytes) -> int:
    if len(payload) != 4:
        raise ProtocolError("bad DONE payload")
    return struct.unpack("<I", payload)[0]


@dataclass
class Preview:
    width: int
    height: int
    rgb: bytes          # width*height*3, the exact model input before quantization


def decode_preview(payload: bytes) -> Preview:
    if len(payload) < 5:
        raise ProtocolError("bad PREVIEW payload")
    w, h, ch = struct.unpack_from("<HHB", payload)
    if ch != 3 or len(payload) != 5 + w * h * 3:
        raise ProtocolError("PREVIEW size mismatch")
    return Preview(w, h, payload[5:])


@dataclass
class Cell:
    gx: int
    gy: int
    q_litter: int
    q_background: int
    p_litter: float
    p_background: float
    x0: int
    y0: int
    x1: int
    y1: int
    cx: int
    cy: int


@dataclass
class Region:
    """Approximate group of adjacent positive cells. NOT a bounding box predicted by the model."""
    gx0: int
    gy0: int
    gx1: int
    gy1: int
    n_cells: int
    max_p: float
    mean_p: float
    centroid_x: float
    centroid_y: float
    x0: int
    y0: int
    x1: int
    y1: int
    material: str = ""            # multi-class model: dominant material (ESP32 "region" log line)
    material_share: float = 0.0


@dataclass
class DetectionResult:
    jpeg_width: int
    jpeg_height: int
    decoded_width: int
    decoded_height: int
    jpeg_scale_shift: int
    flags: int
    input_size: int
    grid_size: int
    cell_size: int
    threshold: float
    decode_us: int
    quantize_us: int
    inference_us: int
    postprocess_us: int
    output_scale: float
    output_zero_point: int
    max_litter_prob: float
    positive_cells: int
    cells: list[Cell] = field(default_factory=list)
    regions: list[Region] = field(default_factory=list)
    grid_q: list[int] = field(default_factory=list)
    total_ms: int | None = None          # filled from DONE
    preview: Preview | None = None       # filled from PREVIEW

    @property
    def inference_ms(self) -> float:
        return self.inference_us / 1000.0

    @property
    def progressive(self) -> bool:
        return bool(self.flags & RESULT_FLAG_PROGRESSIVE)

    def litter_probability_grid(self) -> list[list[float]]:
        g = self.grid_size
        return [[(self.grid_q[r * g + c] - self.output_zero_point) * self.output_scale for c in range(g)]
                for r in range(g)]


RESULT_HEADER = struct.Struct("<BHHHHBBBBBfIIIIfifHH")
CELL = struct.Struct("<BBbbffHHHHHH")
REGION = struct.Struct("<BBBBHffffHHHH")


def decode_result(payload: bytes) -> DetectionResult:
    if len(payload) < RESULT_HEADER.size:
        raise ProtocolError("RESULT payload too short")
    h = RESULT_HEADER.unpack_from(payload)
    if h[0] != 1:
        raise ProtocolError(f"unsupported RESULT version {h[0]}")
    res = DetectionResult(
        jpeg_width=h[1], jpeg_height=h[2], decoded_width=h[3], decoded_height=h[4],
        jpeg_scale_shift=h[5], flags=h[6], input_size=h[7], grid_size=h[8], cell_size=h[9],
        threshold=h[10], decode_us=h[11], quantize_us=h[12], inference_us=h[13], postprocess_us=h[14],
        output_scale=h[15], output_zero_point=h[16], max_litter_prob=h[17], positive_cells=h[18])
    n_cells = h[19]
    pos = RESULT_HEADER.size
    need = pos + n_cells * CELL.size + 1
    if len(payload) < need:
        raise ProtocolError("RESULT truncated in cell list")
    for _ in range(n_cells):
        res.cells.append(Cell(*CELL.unpack_from(payload, pos)))
        pos += CELL.size
    n_regions = payload[pos]
    pos += 1
    if len(payload) < pos + n_regions * REGION.size + res.grid_size ** 2:
        raise ProtocolError("RESULT truncated in region list / grid")
    for _ in range(n_regions):
        res.regions.append(Region(*REGION.unpack_from(payload, pos)))
        pos += REGION.size
    g2 = res.grid_size ** 2
    res.grid_q = list(struct.unpack_from(f"<{g2}b", payload, pos))
    pos += g2
    if pos != len(payload):
        raise ProtocolError(f"RESULT has {len(payload) - pos} unexpected trailing bytes")
    return res


def encode_result(res: DetectionResult) -> bytes:
    """Device-side encoder (used by tests and the fake device)."""
    out = bytearray(RESULT_HEADER.pack(
        1, res.jpeg_width, res.jpeg_height, res.decoded_width, res.decoded_height, res.jpeg_scale_shift,
        res.flags, res.input_size, res.grid_size, res.cell_size, res.threshold, res.decode_us,
        res.quantize_us, res.inference_us, res.postprocess_us, res.output_scale, res.output_zero_point,
        res.max_litter_prob, res.positive_cells, len(res.cells)))
    for c in res.cells:
        out += CELL.pack(c.gx, c.gy, c.q_litter, c.q_background, c.p_litter, c.p_background,
                         c.x0, c.y0, c.x1, c.y1, c.cx, c.cy)
    out.append(len(res.regions))
    for r in res.regions:
        out += REGION.pack(r.gx0, r.gy0, r.gx1, r.gy1, r.n_cells, r.max_p, r.mean_p, r.centroid_x,
                           r.centroid_y, r.x0, r.y0, r.x1, r.y1)
    out += struct.pack(f"<{len(res.grid_q)}b", *res.grid_q)
    return bytes(out)
