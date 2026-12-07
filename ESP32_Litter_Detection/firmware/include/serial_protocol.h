// Binary serial protocol v1 (see docs/PROTOCOL.md). Portable C++: no Arduino dependency,
// so the same code is unit-tested on the PC.
//
// Frame: A5 5A | type u8 | seq u16 | len u16 | payload[len] | crc32 u32 (over type..payload)
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace proto {

static const uint8_t kSof1 = 0xA5;
static const uint8_t kSof2 = 0x5A;
static const size_t kHeaderSize = 7;   // SOF(2) + type(1) + seq(2) + len(2)
static const size_t kCrcSize = 4;
static const uint8_t kProtocolVersion = 1;

enum MsgType : uint8_t {
    MSG_HELLO = 0x01,
    MSG_START = 0x02,
    MSG_DATA = 0x03,
    MSG_END = 0x04,
    MSG_ABORT = 0x05,
    MSG_READY = 0x81,
    MSG_RECEIVING = 0x82,
    MSG_ACK = 0x83,
    MSG_PROCESSING = 0x84,
    MSG_RESULT = 0x85,
    MSG_PREVIEW = 0x86,
    MSG_DONE = 0x87,
    MSG_LOG = 0x8E,
    MSG_ERROR = 0x8F,
};

enum AckStatus : uint8_t { ACK_OK = 0, ACK_CRC_ERROR = 1, ACK_OUT_OF_ORDER = 2 };

enum Stage : uint8_t {
    STAGE_VALIDATING = 1,
    STAGE_DECODING = 2,
    STAGE_QUANTIZING = 3,
    STAGE_INFERENCE = 4,
    STAGE_POSTPROCESS = 5,
};

enum ErrorCode : uint16_t {
    ERR_BAD_STATE = 1,
    ERR_BAD_PAYLOAD = 2,
    ERR_TOO_LARGE = 3,
    ERR_NO_MEMORY = 4,
    ERR_TIMEOUT = 5,
    ERR_CRC_MISMATCH = 6,
    ERR_SIZE_MISMATCH = 7,
    ERR_NOT_JPEG = 8,
    ERR_UNSUPPORTED_JPEG = 9,
    ERR_DECODE_FAILED = 10,
    ERR_BAD_DIMENSIONS = 11,
    ERR_MODEL_NOT_READY = 12,
    ERR_INFERENCE_FAILED = 13,
    ERR_ABORTED = 14,
    ERR_INTERNAL = 15,
    ERR_UNKNOWN_COMMAND = 16,
};

static const uint8_t START_FLAG_PREVIEW = 0x01;
static const uint8_t RESULT_FLAG_PROGRESSIVE = 0x01;
static const uint8_t RESULT_FLAG_GRAYSCALE = 0x02;

// ---------------------------------------------------------------- CRC-32/IEEE
// Same polynomial and conventions as zlib.crc32 (reflected 0xEDB88320, init/xorout 0xFFFFFFFF).
class Crc32 {
public:
    Crc32() { reset(); }
    void reset() { state_ = 0xFFFFFFFFu; }
    void update(const uint8_t* data, size_t len) {
        const uint32_t* t = table();
        uint32_t c = state_;
        for (size_t i = 0; i < len; ++i) c = t[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
        state_ = c;
    }
    uint32_t value() const { return state_ ^ 0xFFFFFFFFu; }
    static uint32_t compute(const uint8_t* data, size_t len) {
        Crc32 c;
        c.update(data, len);
        return c.value();
    }

private:
    static const uint32_t* table() {
        static uint32_t t[256];
        static bool ready = false;
        if (!ready) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                t[i] = c;
            }
            ready = true;
        }
        return t;
    }
    uint32_t state_;
};

// ---------------------------------------------------------------- little-endian helpers
class ByteWriter {
public:
    ByteWriter(uint8_t* buf, size_t cap) : buf_(buf), cap_(cap), len_(0), overflow_(false) {}
    void u8(uint8_t v) { put(&v, 1); }
    void i8(int8_t v) { u8(static_cast<uint8_t>(v)); }
    void u16(uint16_t v) {
        uint8_t b[2] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8)};
        put(b, 2);
    }
    void u32(uint32_t v) {
        uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8),
                        static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 24)};
        put(b, 4);
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) {
        uint32_t u;
        memcpy(&u, &v, 4);
        u32(u);
    }
    void bytes(const void* p, size_t n) { put(static_cast<const uint8_t*>(p), n); }
    void str(const char* s) { bytes(s, strlen(s)); }
    size_t size() const { return len_; }
    bool overflow() const { return overflow_; }

private:
    void put(const uint8_t* p, size_t n) {
        if (len_ + n > cap_) {
            overflow_ = true;
            return;
        }
        memcpy(buf_ + len_, p, n);
        len_ += n;
    }
    uint8_t* buf_;
    size_t cap_;
    size_t len_;
    bool overflow_;
};

class ByteReader {
public:
    ByteReader(const uint8_t* buf, size_t len) : buf_(buf), len_(len), pos_(0), error_(false) {}
    uint8_t u8() {
        uint8_t v = 0;
        get(&v, 1);
        return v;
    }
    uint16_t u16() {
        uint8_t b[2] = {0, 0};
        get(b, 2);
        return static_cast<uint16_t>(b[0] | (b[1] << 8));
    }
    uint32_t u32() {
        uint8_t b[4] = {0, 0, 0, 0};
        get(b, 4);
        return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    }
    float f32() {
        uint32_t u = u32();
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    void skip(size_t n) {
        if (pos_ + n > len_) {
            error_ = true;
            pos_ = len_;
        } else {
            pos_ += n;
        }
    }
    const uint8_t* ptr() const { return buf_ + pos_; }
    size_t remaining() const { return len_ - pos_; }
    bool error() const { return error_; }

private:
    void get(uint8_t* out, size_t n) {
        if (pos_ + n > len_) {
            error_ = true;
            pos_ = len_;
            return;
        }
        memcpy(out, buf_ + pos_, n);
        pos_ += n;
    }
    const uint8_t* buf_;
    size_t len_;
    size_t pos_;
    bool error_;
};

// ---------------------------------------------------------------- frame parser
// Byte-by-byte state machine. Never needs the whole image in one read: call feed() with
// whatever the serial driver returned, as often as needed.
struct Frame {
    uint8_t type;
    uint16_t seq;
    uint16_t len;
    const uint8_t* payload;   // valid until the next feed()
};

template <size_t kMaxPayload>
class FrameParser {
public:
    enum Result { NEED_MORE, FRAME_READY, FRAME_BAD };

    FrameParser() { reset(); }

    void reset() {
        state_ = WAIT_SOF1;
        pos_ = 0;
    }
    bool in_frame() const { return state_ != WAIT_SOF1; }

    uint32_t bad_frames() const { return bad_frames_; }

    // Feed one byte. FRAME_READY: frame() is valid. FRAME_BAD: a frame with a wrong CRC or an
    // impossible length was dropped (the caller may ask the PC to resend).
    Result feed(uint8_t b) {
        switch (state_) {
            case WAIT_SOF1:
                if (b == kSof1) state_ = WAIT_SOF2;
                return NEED_MORE;
            case WAIT_SOF2:
                if (b == kSof2) {
                    state_ = HEADER;
                    pos_ = 0;
                } else if (b != kSof1) {
                    state_ = WAIT_SOF1;
                }
                return NEED_MORE;
            case HEADER:
                header_[pos_++] = b;
                if (pos_ == 5) {
                    frame_.type = header_[0];
                    frame_.seq = static_cast<uint16_t>(header_[1] | (header_[2] << 8));
                    frame_.len = static_cast<uint16_t>(header_[3] | (header_[4] << 8));
                    if (frame_.len > kMaxPayload) {
                        // Impossible length: noise that looked like a SOF. Resynchronise.
                        ++bad_frames_;
                        reset();
                        return FRAME_BAD;
                    }
                    pos_ = 0;
                    state_ = frame_.len ? PAYLOAD : CRC;
                }
                return NEED_MORE;
            case PAYLOAD:
                payload_[pos_++] = b;
                if (pos_ == frame_.len) {
                    pos_ = 0;
                    state_ = CRC;
                }
                return NEED_MORE;
            case CRC:
                crc_bytes_[pos_++] = b;
                if (pos_ < 4) return NEED_MORE;
                {
                    const uint32_t received = static_cast<uint32_t>(crc_bytes_[0]) |
                                              (static_cast<uint32_t>(crc_bytes_[1]) << 8) |
                                              (static_cast<uint32_t>(crc_bytes_[2]) << 16) |
                                              (static_cast<uint32_t>(crc_bytes_[3]) << 24);
                    Crc32 c;
                    c.update(header_, 5);
                    c.update(payload_, frame_.len);
                    reset();
                    if (c.value() != received) {
                        ++bad_frames_;
                        return FRAME_BAD;
                    }
                    frame_.payload = payload_;
                    return FRAME_READY;
                }
        }
        reset();
        return NEED_MORE;
    }

    const Frame& frame() const { return frame_; }

private:
    enum State { WAIT_SOF1, WAIT_SOF2, HEADER, PAYLOAD, CRC };
    State state_;
    size_t pos_;
    uint8_t header_[5];
    uint8_t crc_bytes_[4];
    uint8_t payload_[kMaxPayload > 0 ? kMaxPayload : 1];
    Frame frame_;
    uint32_t bad_frames_ = 0;
};

// ---------------------------------------------------------------- frame encoder
// Writes header, payload and CRC through a sink (any object with write(const uint8_t*, size_t)).
template <typename Sink>
inline void send_frame(Sink& sink, uint8_t type, uint16_t seq, const uint8_t* payload, size_t len) {
    if (len > 0xFFFFu) return;
    uint8_t hdr[kHeaderSize] = {kSof1,
                                kSof2,
                                type,
                                static_cast<uint8_t>(seq),
                                static_cast<uint8_t>(seq >> 8),
                                static_cast<uint8_t>(len),
                                static_cast<uint8_t>(len >> 8)};
    Crc32 c;
    c.update(hdr + 2, 5);
    if (len) c.update(payload, len);
    const uint32_t v = c.value();
    uint8_t crc[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                      static_cast<uint8_t>(v >> 24)};
    sink.write(hdr, kHeaderSize);
    if (len) sink.write(payload, len);
    sink.write(crc, 4);
}

}  // namespace proto
