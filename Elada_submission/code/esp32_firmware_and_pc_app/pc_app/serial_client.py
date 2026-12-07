"""Serial transport for the ESP32 litter detector.

* list_ports()      - COM port discovery (Espressif / CH34x / CP210x adapters listed first)
* DeviceSession     - blocking protocol client (no Qt): handshake, chunked upload with ACK,
                      retransmission, timeouts, result collection
* SerialWorker      - QObject running a DeviceSession in a background QThread for the GUI

The PC never runs the neural network: it only sends the JPEG and receives the result.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import serial
import serial.tools.list_ports

try:  # pragma: no cover - import style depends on how the app is started
    from . import protocol as P
except ImportError:  # pragma: no cover
    import protocol as P  # type: ignore

log = logging.getLogger("esp32_litter.serial")

BAUD_RATES = [115200, 230400, 460800, 921600, 1500000, 2000000]
DEFAULT_BAUD = 921600

KNOWN_ADAPTERS = {
    0x303A: "Espressif native USB",
    0x1A86: "WCH CH340/CH343",
    0x10C4: "Silicon Labs CP210x",
    0x0403: "FTDI",
}


@dataclass
class PortInfo:
    device: str
    description: str
    hwid: str
    vid: int | None
    pid: int | None

    @property
    def adapter(self) -> str | None:
        return KNOWN_ADAPTERS.get(self.vid) if self.vid is not None else None

    @property
    def likely_esp32(self) -> bool:
        return self.adapter is not None

    @property
    def label(self) -> str:
        extra = f" — {self.adapter}" if self.adapter else ""
        return f"{self.device}: {self.description}{extra}"


def list_ports() -> list[PortInfo]:
    """Available serial ports, likely ESP32 adapters first."""
    ports = [PortInfo(p.device, p.description or "", p.hwid or "", p.vid, p.pid)
             for p in serial.tools.list_ports.comports()]
    return sorted(ports, key=lambda p: (not p.likely_esp32, p.device))


# --------------------------------------------------------------------------- errors
class DeviceError(Exception):
    """Readable error reported to the user."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class DeviceDisconnected(DeviceError):
    pass


class DeviceTimeout(DeviceError):
    pass


class TransferCancelled(DeviceError):
    pass


def describe_device_error(code: int, text: str) -> str:
    name = P.ERROR_NAMES.get(code, f"code {code}")
    hints = {
        3: "The image is larger than the ESP32 accepts. Use a smaller JPG.",
        4: "The ESP32 ran out of memory. Is PSRAM enabled (Tools > PSRAM > OPI PSRAM)?",
        5: "The transfer stalled. Check the cable and try a lower baud rate.",
        6: "The image was corrupted during transfer. Try again or lower the baud rate.",
        8: "The file is not a valid JPEG.",
        9: "This JPEG type is not supported by the ESP32 decoder. Enable 'convert to baseline'.",
        10: "The ESP32 could not decode this JPEG.",
        11: "Image dimensions are outside the supported range.",
        12: "The model failed to initialise on the ESP32 (see device status).",
        13: "TensorFlow Lite Micro failed to run the model.",
    }
    hint = hints.get(code, "")
    return f"ESP32 error {name}: {text}" + (f"\n{hint}" if hint else "")


ProgressFn = Callable[[str, float], None]


# --------------------------------------------------------------------------- session
class DeviceSession:
    """One open serial connection to the ESP32 (blocking API, use from a worker thread)."""

    def __init__(self, port: str, baud: int = DEFAULT_BAUD, *, log_fn: Callable[[str], None] | None = None,
                 serial_factory: Callable[[], serial.Serial] = serial.Serial, chunk_size: int = 4096,
                 ack_timeout: float = 1.5, max_retries: int = 5, handshake_timeout: float = 5.0,
                 processing_timeout: float = 60.0):
        self.port = port
        self.baud = baud
        self.log_fn = log_fn or (lambda msg: log.info(msg))
        self._region_materials: dict[int, tuple[str, float]] = {}
        self._factory = serial_factory
        self.chunk_size = chunk_size
        self.ack_timeout = ack_timeout
        self.max_retries = max_retries
        self.handshake_timeout = handshake_timeout
        self.processing_timeout = processing_timeout
        self.ser: serial.Serial | None = None
        self.parser = P.FrameParser()
        self.info: P.DeviceInfo | None = None
        self._seq = 0
        self._pending: list[P.Frame] = []
        self.retransmissions = 0

    # ----------------------------------------------------------------- connection
    def open(self) -> None:
        ser = self._factory()
        ser.port = self.port
        ser.baudrate = self.baud
        ser.timeout = 0.05
        ser.write_timeout = 5
        # Keep DTR/RTS low: on boards with an auto-reset circuit, toggling them resets the ESP32.
        ser.dtr = False
        ser.rts = False
        try:
            ser.open()
        except (serial.SerialException, OSError) as exc:
            msg = str(exc)
            if "PermissionError" in msg or "Access is denied" in msg or "busy" in msg.lower():
                msg = (f"{self.port} is already in use (Arduino Serial Monitor open?) or access was denied.\n"
                       f"Details: {exc}")
            raise DeviceError(f"Cannot open {self.port}: {msg}") from exc
        self.ser = ser

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:  # noqa: BLE001 - closing a vanished port may raise
                pass
        self.ser = None

    @property
    def is_open(self) -> bool:
        return self.ser is not None and self.ser.is_open

    def handshake(self) -> P.DeviceInfo:
        """Send HELLO until READY arrives (the board may still be booting)."""
        self._require_open()
        try:
            self.ser.reset_input_buffer()
        except (serial.SerialException, OSError) as exc:
            raise DeviceDisconnected(f"Serial port error: {exc}") from exc
        self.parser.reset()
        self._pending.clear()
        deadline = time.monotonic() + self.handshake_timeout
        next_hello = 0.0
        while time.monotonic() < deadline:
            if time.monotonic() >= next_hello:
                self._send(P.MSG_HELLO)
                next_hello = time.monotonic() + 0.5
            frame = self._next_frame(0.1)
            if frame and frame.type == P.MSG_READY:
                self.info = P.decode_ready(frame.payload)
                if self.info.protocol_version != P.PROTOCOL_VERSION:
                    raise DeviceError(f"Protocol version mismatch: ESP32 v{self.info.protocol_version}, "
                                      f"PC app v{P.PROTOCOL_VERSION}. Re-flash the firmware.")
                return self.info
        raise DeviceTimeout(
            f"No answer from the ESP32 on {self.port} at {self.baud} baud.\n"
            "Check: firmware uploaded, correct COM port, baud rate (UART bridge only), "
            "Arduino Serial Monitor closed, 'USB CDC On Boot' matches the USB port you use.")

    def poll_idle(self) -> None:
        """Non-blocking read while idle: surfaces LOG frames, boot text and disconnections."""
        if not self.is_open:
            return
        for frame in self._pending + self._read_available():
            if frame.type == P.MSG_READY:
                self.info = P.decode_ready(frame.payload)
                if frame.seq == 0:
                    self.log_fn("ESP32 sent READY on its own: it has restarted.")
            elif frame.type == P.MSG_ERROR:
                code, text = P.decode_error(frame.payload)
                self.log_fn(f"[ESP32 ERROR {P.ERROR_NAMES.get(code, code)}] {text}")
        self._pending.clear()

    # ----------------------------------------------------------------- detection
    def detect(self, jpeg: bytes, threshold: float = 0.0, preview: bool = False,
               progress: ProgressFn | None = None, cancel: threading.Event | None = None) -> P.DetectionResult:
        """Upload a JPEG, wait for the ESP32 result. Raises DeviceError subclasses."""
        self._require_open()
        if self.info is None:
            self.handshake()
        info = self.info
        progress = progress or (lambda text, frac: None)
        cancel = cancel or threading.Event()
        if not jpeg:
            raise DeviceError("The image file is empty.")
        if len(jpeg) > info.max_jpeg_bytes:
            raise DeviceError(f"The image is {len(jpeg) / 1e6:.2f} MB; the ESP32 accepts at most "
                              f"{info.max_jpeg_bytes / 1e6:.2f} MB.")
        if not info.model_ok:
            raise DeviceError(f"The model is not ready on the ESP32: {info.status_text}")
        self._pending.clear()
        self._region_materials = {}
        size = len(jpeg)
        t0 = time.monotonic()

        # START -> RECEIVING
        progress("Starting transfer", 0.0)
        start_seq = self._send(P.MSG_START, P.encode_start(size, P.crc32(jpeg), threshold, preview))
        frame = self._wait_for({P.MSG_RECEIVING}, self.ack_timeout * 2, cancel, seq=start_seq)
        dev_size, max_chunk = P.decode_receiving(frame.payload)
        if dev_size != size:
            raise DeviceError("ESP32 acknowledged a different image size.")
        chunk = max(64, min(self.chunk_size, max_chunk))

        # DATA chunks, stop-and-wait with retransmission
        offset = 0
        retries = 0
        while offset < size:
            if cancel.is_set():
                self._abort()
            piece = jpeg[offset:offset + chunk]
            self._send(P.MSG_DATA, P.encode_data(offset, piece))
            new_offset = self._wait_ack(offset, cancel)
            if new_offset is None:                      # timeout or CRC error report: resend
                retries += 1
                self.retransmissions += 1
                if retries > self.max_retries:
                    raise DeviceTimeout(f"No valid ACK for the chunk at offset {offset} after "
                                        f"{self.max_retries} retries. Check the cable / lower the baud rate.")
                continue
            retries = 0
            offset = new_offset
            progress(f"Sending image {offset / 1024:.0f}/{size / 1024:.0f} KB", 0.7 * offset / size)
        transfer_s = time.monotonic() - t0

        # END -> PROCESSING* -> PREVIEW? -> RESULT -> DONE
        end_seq = self._send(P.MSG_END, P.encode_end(size))
        progress("ESP32 processing", 0.7)
        result: P.DetectionResult | None = None
        preview_img: P.Preview | None = None
        deadline = time.monotonic() + self.processing_timeout
        while True:
            if cancel.is_set():
                self._abort()
            frame = self._next_frame(0.1)
            if frame is None:
                if time.monotonic() > deadline:
                    raise DeviceTimeout("The ESP32 did not finish processing in time.")
                continue
            if frame.type == P.MSG_ERROR:
                code, text = P.decode_error(frame.payload)
                raise DeviceError(describe_device_error(code, text), code)
            if frame.type == P.MSG_READY and frame.seq == 0:
                raise DeviceDisconnected("The ESP32 restarted while processing (crash or power problem). "
                                         "See the log for any boot/crash messages.")
            if frame.seq != end_seq:
                continue   # stale frame from an earlier exchange
            if frame.type == P.MSG_PROCESSING:
                stage = frame.payload[0] if frame.payload else 0
                progress(P.STAGE_NAMES.get(stage, "Processing"), 0.7 + 0.06 * stage)
                deadline = time.monotonic() + self.processing_timeout
            elif frame.type == P.MSG_PREVIEW:
                preview_img = P.decode_preview(frame.payload)
            elif frame.type == P.MSG_RESULT:
                result = P.decode_result(frame.payload)
            elif frame.type == P.MSG_DONE:
                if result is None:
                    raise DeviceError("ESP32 sent DONE without a RESULT.")
                result.total_ms = P.decode_done(frame.payload)
                result.preview = preview_img
                for i, reg in enumerate(result.regions, 1):
                    if i in self._region_materials:
                        reg.material, reg.material_share = self._region_materials[i]
                result.transfer_s = transfer_s          # type: ignore[attr-defined]
                progress("Done", 1.0)
                return result

    # ----------------------------------------------------------------- internals
    def _require_open(self) -> None:
        if not self.is_open:
            raise DeviceDisconnected("Not connected.")

    def _send(self, msg_type: int, payload: bytes = b"") -> int:
        self._seq = (self._seq + 1) & 0xFFFF or 1
        data = P.encode_frame(msg_type, self._seq, payload)
        try:
            self.ser.write(data)
        except serial.SerialTimeoutException as exc:
            raise DeviceTimeout("Writing to the serial port timed out.") from exc
        except (serial.SerialException, OSError) as exc:
            raise DeviceDisconnected(f"The ESP32 was disconnected ({exc}).") from exc
        return self._seq

    def _read_available(self) -> list[P.Frame]:
        try:
            waiting = self.ser.in_waiting
            data = self.ser.read(waiting if waiting else 1)
        except (serial.SerialException, OSError, TypeError, AttributeError) as exc:
            raise DeviceDisconnected(f"The ESP32 was disconnected ({exc}).") from exc
        frames = list(self.parser.feed(data)) if data else []
        junk = self.parser.take_junk_text().strip()
        if junk:
            self.log_fn(f"[ESP32 text] {junk}")
        out = []
        for f in frames:
            if f.type == P.MSG_LOG:
                level, text = P.decode_log(f.payload)
                parts = text.split()
                if len(parts) == 4 and parts[0] == "region" and parts[1].isdigit():
                    try:
                        self._region_materials[int(parts[1])] = (parts[2], float(parts[3]))
                    except ValueError:
                        pass
                self.log_fn(f"[ESP32 {P.LOG_LEVELS.get(level, level)}] {text}")
            else:
                out.append(f)
        return out

    def _next_frame(self, timeout: float) -> P.Frame | None:
        deadline = time.monotonic() + timeout
        while not self._pending:
            self._pending.extend(self._read_available())
            if self._pending or time.monotonic() >= deadline:
                break
        return self._pending.pop(0) if self._pending else None

    def _wait_for(self, types: set[int], timeout: float, cancel: threading.Event, seq: int | None) -> P.Frame:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cancel.is_set():
                self._abort()
            frame = self._next_frame(min(0.1, max(0.0, deadline - time.monotonic())))
            if frame is None:
                continue
            if frame.type == P.MSG_ERROR:
                code, text = P.decode_error(frame.payload)
                raise DeviceError(describe_device_error(code, text), code)
            if frame.type == P.MSG_READY and frame.seq == 0:
                raise DeviceDisconnected("The ESP32 restarted during the transfer.")
            if frame.type in types and (seq is None or frame.seq == seq):
                return frame
        raise DeviceTimeout(f"Timed out waiting for {', '.join(P.MSG_NAMES[t] for t in types)} from the ESP32.")

    def _wait_ack(self, offset: int, cancel: threading.Event) -> int | None:
        """Wait for the ACK of the chunk sent at 'offset'.

        Returns the offset to send next, or None to resend the same chunk (timeout or the ESP32
        reported a corrupted frame). Stale ACKs of earlier chunks are ignored.
        """
        deadline = time.monotonic() + self.ack_timeout
        while time.monotonic() < deadline:
            if cancel.is_set():
                self._abort()
            frame = self._next_frame(min(0.1, max(0.0, deadline - time.monotonic())))
            if frame is None:
                continue
            if frame.type == P.MSG_ERROR:
                code, text = P.decode_error(frame.payload)
                raise DeviceError(describe_device_error(code, text), code)
            if frame.type == P.MSG_READY and frame.seq == 0:
                raise DeviceDisconnected("The ESP32 restarted during the transfer.")
            if frame.type != P.MSG_ACK:
                continue
            next_offset, status = P.decode_ack(frame.payload)
            if next_offset > offset:
                return next_offset                    # the ESP32 has this chunk (or more)
            if next_offset < offset:
                return next_offset                    # the ESP32 is behind: rewind
            if status in (P.ACK_CRC_ERROR, P.ACK_OUT_OF_ORDER):
                return None                           # resend this chunk now
            # status OK with next_offset == offset: stale ACK of an earlier chunk, keep waiting
        return None

    def _abort(self) -> None:
        try:
            self._send(P.MSG_ABORT)
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                frame = self._next_frame(0.1)
                if frame and frame.type == P.MSG_ERROR:
                    break
        except DeviceError:
            pass
        raise TransferCancelled("Detection cancelled.")


# --------------------------------------------------------------------------- Qt worker
from PySide6.QtCore import QObject, QTimer, Signal, Slot  # noqa: E402


class SerialWorker(QObject):
    """Owns the DeviceSession; lives in a QThread so the GUI never blocks."""

    connected = Signal(object)            # DeviceInfo
    disconnected = Signal(str)            # reason ("" when closed by the user)
    progress = Signal(str, int)           # text, percent
    result_ready = Signal(object)         # DetectionResult
    failed = Signal(str, str)             # title, message
    log_message = Signal(str)
    busy_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self.session: DeviceSession | None = None
        self._cancel = threading.Event()
        self._timer: QTimer | None = None

    def cancel(self) -> None:
        """Thread-safe: may be called directly from the GUI thread."""
        self._cancel.set()

    @Slot()
    def setup(self) -> None:
        self._timer = QTimer()
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._idle_poll)
        self._timer.start()

    @Slot(str, int)
    def open_port(self, port: str, baud: int) -> None:
        self.close_port(silent=True)
        self.busy_changed.emit(True)
        session = DeviceSession(port, baud, log_fn=self.log_message.emit)
        try:
            session.open()
            self.log_message.emit(f"Opened {port} at {baud} baud, waiting for READY...")
            info = session.handshake()
        except DeviceError as exc:
            session.close()
            self.failed.emit("Connection failed", str(exc))
            self.disconnected.emit(str(exc))
        else:
            self.session = session
            self.connected.emit(info)
        finally:
            self.busy_changed.emit(False)

    @Slot()
    def close_port(self, silent: bool = False) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
            if not silent:
                self.disconnected.emit("")

    @Slot(object, float, bool)
    def run_detection(self, jpeg: bytes, threshold: float, preview: bool) -> None:
        if self.session is None:
            self.failed.emit("Not connected", "Connect to the ESP32 first.")
            return
        self._cancel.clear()
        self.busy_changed.emit(True)
        try:
            result = self.session.detect(jpeg, threshold, preview,
                                         progress=lambda t, f: self.progress.emit(t, int(f * 100)),
                                         cancel=self._cancel)
        except TransferCancelled as exc:
            self.progress.emit(str(exc), 0)
            self.log_message.emit(str(exc))
        except DeviceDisconnected as exc:
            self.close_port(silent=True)
            self.failed.emit("ESP32 disconnected", str(exc))
            self.disconnected.emit(str(exc))
        except DeviceError as exc:
            self.failed.emit("Detection failed", str(exc))
        except Exception as exc:  # noqa: BLE001 - never kill the worker thread
            log.exception("unexpected error")
            self.failed.emit("Unexpected error", f"{type(exc).__name__}: {exc}")
        else:
            self.result_ready.emit(result)
        finally:
            self.busy_changed.emit(False)

    @Slot()
    def _idle_poll(self) -> None:
        if self.session is None:
            return
        try:
            self.session.poll_idle()
        except DeviceDisconnected as exc:
            self.close_port(silent=True)
            self.failed.emit("ESP32 disconnected", str(exc))
            self.disconnected.emit(str(exc))

    @Slot()
    def shutdown(self) -> None:
        if self._timer:
            self._timer.stop()
        self.close_port(silent=True)
