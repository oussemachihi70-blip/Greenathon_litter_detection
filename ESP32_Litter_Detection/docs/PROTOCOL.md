# Serial protocol v1 — PC ⇄ ESP32-S3

Shared reference for `firmware/ESP32_Litter_Detection/serial_protocol.h` (C++) and
`pc_app/protocol.py` (Python). Both implementations are tested against each other
(`tests/test_firmware_host.py`).

All integers are **little-endian**. Floats are IEEE-754 `float32`, little-endian.

## 1. Frame format

Every message, in both directions, is one binary frame:

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 1 | `SOF1` = `0xA5` | start of frame |
| 1 | 1 | `SOF2` = `0x5A` | |
| 2 | 1 | `type` | message identifier (table below) |
| 3 | 2 | `seq` | PC: incremented per frame. ESP: echoes the `seq` of the request it answers (0 for unsolicited frames) |
| 5 | 2 | `len` | payload length `N` (0…65535) |
| 7 | N | `payload` | |
| 7+N | 4 | `crc32` | CRC-32/IEEE (same as `zlib.crc32`) over bytes `2 … 7+N-1` (type, seq, len, payload) |

Receivers scan for `A5 5A`, read the header, reject frames whose `len` exceeds their limit
(ESP32: `APP_MAX_CHUNK + 16`), and drop frames whose CRC does not match, then search for the
next `A5 5A` (the PC parser restarts one byte after the rejected `SOF1`; the ESP32 parser
restarts after the dropped frame and relies on the PC resending it). Both resynchronise on
noise, boot messages or partial frames. An incomplete frame is discarded if no byte arrives
for `APP_FRAME_BYTE_TIMEOUT_MS` (500 ms).

Bytes outside frames (ROM boot log, crash dumps) are ignored by the protocol; the PC app
shows printable ones in its log panel because they help diagnose resets.

## 2. Message types

### PC → ESP32

| Type | Name | Payload |
|---|---|---|
| `0x01` | `HELLO` | empty — asks for `READY` |
| `0x02` | `START` | `u32 jpeg_size`, `u32 jpeg_crc32`, `f32 threshold` (≤0 or >1 ⇒ firmware default), `u8 flags` (bit0 = send `PREVIEW`), `u8[3] reserved` — 16 bytes |
| `0x03` | `DATA` | `u32 offset`, then `1…max_chunk` image bytes |
| `0x04` | `END` | `u32 total_size` |
| `0x05` | `ABORT` | empty — cancels the current transfer |

### ESP32 → PC

| Type | Name | Payload |
|---|---|---|
| `0x81` | `READY` | device information (§4). Also sent unsolicited (`seq`=0) after boot |
| `0x82` | `RECEIVING` | `u32 jpeg_size`, `u16 max_chunk` |
| `0x83` | `ACK` | `u32 next_offset`, `u8 status` (0 = OK, 1 = corrupted frame — resend, 2 = unexpected offset — resend from `next_offset`) |
| `0x84` | `PROCESSING` | `u8 stage` (1 = validating, 2 = decoding + resizing, 3 = quantizing, 4 = inference, 5 = post-processing) |
| `0x85` | `RESULT` | detection result (§5) |
| `0x86` | `PREVIEW` | `u16 width`, `u16 height`, `u8 channels`=3, then `width*height*3` RGB bytes: the exact model input **before** INT8 quantization |
| `0x87` | `DONE` | `u32 total_ms` (END received → result sent) |
| `0x8E` | `LOG` | `u8 level` (0 debug, 1 info, 2 warning, 3 error), UTF-8 text |
| `0x8F` | `ERROR` | `u16 code`, UTF-8 text |

## 3. Sequence

```
PC                                   ESP32
HELLO                ───────────►
                     ◄───────────    READY(info)
START(size, crc, thr, flags) ───►    validate size, allocate PSRAM buffer
                     ◄───────────    RECEIVING(size, max_chunk)   | ERROR(TOO_LARGE / NO_MEMORY / ...)
DATA(offset=0, …)    ───────────►
                     ◄───────────    ACK(next_offset)
DATA(offset=n, …)    ───────────►    (one chunk in flight at a time = flow control)
                     ◄───────────    ACK(next_offset)
…
END(total)           ───────────►    check size + whole-file CRC32
                     ◄───────────    PROCESSING(1..5)   (several)
                     ◄───────────    PREVIEW            (only if flags bit0)
                     ◄───────────    RESULT
                     ◄───────────    DONE(total_ms)     | ERROR(code, text) at any point
```

Rules:
* Only one `DATA` frame is in flight; the PC waits for its `ACK` (stop-and-wait). This gives
  flow control on UART bridges without RTS/CTS and on USB CDC.
* `ACK.status = 1` (CRC error seen) or a missing `ACK` after `ack_timeout` (PC default 1.5 s)
  ⇒ the PC resends the chunk (max 5 retries). Duplicate chunks are acknowledged but ignored.
* `ACK.status = 2` ⇒ the PC resumes from `next_offset`.
* After `DONE` or `ERROR` the ESP32 frees every image buffer and returns to idle.
* No valid frame for `APP_RX_TIMEOUT_MS` (5 s) while receiving ⇒ `ERROR(TIMEOUT)` and the
  transfer is dropped.
* `HELLO` or a new `START` during a transfer cancels the old transfer.

## 4. `READY` payload (device information)

| Field | Type |
|---|---|
| protocol_version | u8 (=1) |
| fw_major, fw_minor, fw_patch | 3 × u8 |
| model_ok | u8 (1 = interpreter ready) |
| input_size | u16 (model input width = height) |
| input_channels | u8 |
| grid_size | u8 |
| cell_size | u8 |
| num_classes | u8 |
| input_scale, input_zero_point | f32, i32 |
| output_scale, output_zero_point | f32, i32 |
| default_threshold | f32 |
| max_jpeg_bytes | u32 |
| max_chunk | u16 |
| arena_size, arena_used | u32, u32 |
| psram_total, psram_free, heap_free | 3 × u32 |
| status text | UTF-8, rest of payload (e.g. `OK` or the init error) |

## 5. `RESULT` payload

Header:

| Field | Type | Notes |
|---|---|---|
| result_version | u8 | =1 |
| jpeg_width, jpeg_height | u16, u16 | original JPEG size (from SOF marker) |
| decoded_width, decoded_height | u16, u16 | size actually decoded (JPEG DCT scaling) |
| jpeg_scale_shift | u8 | decoded = ceil(original / 2^shift) |
| flags | u8 | bit0 = progressive JPEG (DC-only 1/8 decode), bit1 = grayscale JPEG |
| input_size, grid_size, cell_size | 3 × u8 | |
| threshold | f32 | threshold actually used |
| decode_us, quantize_us, inference_us, postprocess_us | 4 × u32 | |
| output_scale, output_zero_point | f32, i32 | |
| max_litter_prob | f32 | |
| positive_cells | u16 | number of cells ≥ threshold |
| n_cells | u16 | number of cell records that follow (= positive_cells) |

`n_cells` × cell record (24 bytes):

| Field | Type | Notes |
|---|---|---|
| gx, gy | u8, u8 | grid column / row |
| q_litter, q_background | i8, i8 | raw INT8 outputs |
| p_litter, p_background | f32, f32 | dequantized: `(q - zero_point) * scale` |
| x0, y0, x1, y1 | 4 × u16 | cell area in **original JPEG pixels** (end exclusive) |
| cx, cy | u16, u16 | cell centre in original JPEG pixels |

Then `u8 n_regions` × region record (30 bytes) — **approximate** connected-component groups
of adjacent positive cells (8-neighbourhood), not model bounding boxes:

| Field | Type |
|---|---|
| gx0, gy0, gx1, gy1 | 4 × u8 (inclusive grid bounds) |
| n_cells | u16 |
| max_p, mean_p | f32, f32 |
| centroid_x, centroid_y | f32, f32 (original pixels, weighted by p_litter) |
| x0, y0, x1, y1 | 4 × u16 (original pixels, end exclusive) |

Finally `grid_size²` × i8: raw litter outputs for every cell, row-major (used for the heat map).

Coordinate mapping: the model sees the JPEG stretched to a square, so model pixel `u` maps to
original pixel `u * W / S` (and `v * H / S`). Cell `(gx, gy)` covers model pixels
`[gx*8, gx*8+8) × [gy*8, gy*8+8)`.

## 6. Error codes

| Code | Name | Meaning |
|---|---|---|
| 1 | BAD_STATE | command not valid now (e.g. DATA without START) |
| 2 | BAD_PAYLOAD | malformed message |
| 3 | TOO_LARGE | `jpeg_size` is 0 or above `max_jpeg_bytes` |
| 4 | NO_MEMORY | PSRAM/heap allocation failed |
| 5 | TIMEOUT | transfer stalled |
| 6 | CRC_MISMATCH | whole-file CRC32 differs |
| 7 | SIZE_MISMATCH | END size differs from START size / missing bytes |
| 8 | NOT_JPEG | no SOI / no SOF marker |
| 9 | UNSUPPORTED_JPEG | lossless, arithmetic, 12-bit, CMYK, extended-sequential… |
| 10 | DECODE_FAILED | decoder error or incomplete image |
| 11 | BAD_DIMENSIONS | width/height 0 or above `APP_MAX_JPEG_DIMENSION` |
| 12 | MODEL_NOT_READY | interpreter failed to initialise |
| 13 | INFERENCE_FAILED | `Invoke()` failed |
| 14 | ABORTED | cancelled by the PC |
| 15 | INTERNAL | unexpected internal error |
| 16 | UNKNOWN_COMMAND | unknown message type |
