// Device application: serial protocol state machine + image pipeline.
//
//   receive JPEG (chunks, ACK, CRC) -> validate -> decode + PIL-exact resize (streaming)
//   -> INT8 quantization -> TFLite Micro inference -> FOMO post-processing -> RESULT
//
// Hardware access goes through the small Hal interface, so this file is shared by the
// ESP32 firmware (src/main.cpp) and the PC test build (tests/host/host_firmware.cpp).
#pragma once

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "fomo_detection.h"
#include "image_preprocessing.h"
#include "inference_engine.h"
#include "jpeg_decoder.h"
#include "serial_protocol.h"

class Hal {
public:
    virtual ~Hal() {}
    virtual size_t read(uint8_t* buf, size_t max) = 0;          // non-blocking, returns bytes read
    virtual void write(const uint8_t* data, size_t len) = 0;
    virtual uint32_t millis() = 0;
    virtual uint32_t micros() = 0;
    virtual void* alloc_large(size_t bytes) = 0;                 // PSRAM preferred, 16-byte aligned
    virtual void release(void* p) = 0;
    virtual void yield() = 0;
    virtual void memory_stats(uint32_t& psram_total, uint32_t& psram_free, uint32_t& heap_free) = 0;
    // Optional status screen (OLED on the ESP32; no-op in the PC test build).
    enum Status { ST_READY, ST_RECEIVING, ST_DETECTING, ST_LITTER, ST_NO_LITTER, ST_ERROR };
    virtual void show_status(Status st, int cells, float max_p, const char* text) {
        (void)st; (void)cells; (void)max_p; (void)text;
    }
    virtual const char* display_info() { return nullptr; }   // logged once at boot
    virtual float temperature_c() { return -1000.0f; }       // chip temperature, < -500 = unavailable
};

class DeviceApp {
public:
    DeviceApp(Hal& hal, InferenceEngine& engine) : hal_(hal), engine_(engine) {}

    // Call once after the engine is initialised. Sends an unsolicited READY (seq 0).
    void begin() {
        if (engine_.ok()) {
            const size_t n = static_cast<size_t>(engine_.input_size()) * engine_.input_size() * 3;
            model_rgb_ = static_cast<uint8_t*>(hal_.alloc_large(n));
            if (!model_rgb_) {
                boot_error_ = "cannot allocate the model input buffer";
            } else {
                quant_.build(engine_.in_scale(), engine_.in_zero_point());
            }
        }
        send_ready(0);
        log(1, "ESP32 litter detector %d.%d.%d ready: %s", APP_FW_MAJOR, APP_FW_MINOR, APP_FW_PATCH,
            ready() ? engine_.status() : (boot_error_ ? boot_error_ : engine_.status()));
        if (const char* d = hal_.display_info()) log(1, "%s", d);
        hal_.show_status(ready() ? Hal::ST_READY : Hal::ST_ERROR, 0, 0.0f, ready() ? "model OK" : "model not ready");
    }

    // Call from loop(): reads whatever bytes are available, handles frames and timeouts.
    void poll() {
        uint8_t buf[256];
        size_t n;
        while ((n = hal_.read(buf, sizeof(buf))) > 0) {
            last_byte_ms_ = hal_.millis();
            for (size_t i = 0; i < n; ++i) {
                const auto r = parser_.feed(buf[i]);
                if (r == Parser::FRAME_READY) {
                    handle_frame(parser_.frame());
                } else if (r == Parser::FRAME_BAD && state_ == RECEIVING) {
                    send_ack(0, proto::ACK_CRC_ERROR);   // ask for a quick resend
                }
            }
        }
        const uint32_t now = hal_.millis();
        if (parser_.in_frame() && now - last_byte_ms_ > APP_FRAME_BYTE_TIMEOUT_MS) parser_.reset();
        if (state_ == RECEIVING && now - last_rx_ms_ > APP_RX_TIMEOUT_MS) {
            const uint32_t got = received_;
            reset_session();
            send_error(0, proto::ERR_TIMEOUT, "transfer timed out after %u/%u bytes", static_cast<unsigned>(got),
                       static_cast<unsigned>(jpeg_size_));
        }
    }

    bool ready() const { return engine_.ok() && model_rgb_ != nullptr; }

private:
    typedef proto::FrameParser<APP_MAX_CHUNK + 16> Parser;
    enum State { IDLE, RECEIVING };

    struct HalSink {
        Hal& h;
        void write(const uint8_t* d, size_t n) { h.write(d, n); }
    };

    // ------------------------------------------------------------------ frame dispatch
    void handle_frame(const proto::Frame& f) {
        last_rx_ms_ = hal_.millis();
        switch (f.type) {
            case proto::MSG_HELLO:
                if (state_ == RECEIVING) reset_session();
                send_ready(f.seq);
                break;
            case proto::MSG_START:
                on_start(f);
                break;
            case proto::MSG_DATA:
                on_data(f);
                break;
            case proto::MSG_END:
                on_end(f);
                break;
            case proto::MSG_ABORT:
                reset_session();
                send_error(f.seq, proto::ERR_ABORTED, "transfer aborted by the PC");
                break;
            default:
                send_error(f.seq, proto::ERR_UNKNOWN_COMMAND, "unknown message type 0x%02X", f.type);
                break;
        }
    }

    void on_start(const proto::Frame& f) {
        if (state_ == RECEIVING) reset_session();   // a new START cancels the old transfer
        if (f.len != 16) return send_error(f.seq, proto::ERR_BAD_PAYLOAD, "START payload must be 16 bytes");
        if (!ready())
            return send_error(f.seq, proto::ERR_MODEL_NOT_READY, "model not ready: %s",
                              boot_error_ ? boot_error_ : engine_.status());
        proto::ByteReader r(f.payload, f.len);
        const uint32_t size = r.u32();
        const uint32_t crc = r.u32();
        const float thr = r.f32();
        const uint8_t flags = r.u8();
        // Validate the size BEFORE allocating anything.
        if (size == 0 || size > APP_MAX_JPEG_BYTES)
            return send_error(f.seq, proto::ERR_TOO_LARGE, "image size %u bytes is outside 1..%u",
                              static_cast<unsigned>(size), static_cast<unsigned>(APP_MAX_JPEG_BYTES));
        jpeg_ = static_cast<uint8_t*>(hal_.alloc_large(size));
        if (!jpeg_)
            return send_error(f.seq, proto::ERR_NO_MEMORY, "cannot allocate %u bytes for the JPEG",
                              static_cast<unsigned>(size));
        jpeg_size_ = size;
        jpeg_crc_ = crc;
        received_ = 0;
        running_crc_.reset();
        threshold_ = (thr > 0.0f && thr <= 1.0f) ? thr : APP_DEFAULT_THRESHOLD;   // also rejects NaN
        flags_ = flags;
        state_ = RECEIVING;
        last_rx_ms_ = hal_.millis();
        hal_.show_status(Hal::ST_RECEIVING, 0, 0.0f, nullptr);
        uint8_t p[6];
        proto::ByteWriter w(p, sizeof(p));
        w.u32(size);
        w.u16(APP_MAX_CHUNK);
        send(proto::MSG_RECEIVING, f.seq, p, w.size());
    }

    void on_data(const proto::Frame& f) {
        if (state_ != RECEIVING) return send_error(f.seq, proto::ERR_BAD_STATE, "DATA without START");
        if (f.len < 5) return send_error(f.seq, proto::ERR_BAD_PAYLOAD, "empty DATA frame");
        proto::ByteReader r(f.payload, f.len);
        const uint32_t offset = r.u32();
        const uint32_t n = f.len - 4u;
        if (n > APP_MAX_CHUNK) return send_error(f.seq, proto::ERR_BAD_PAYLOAD, "DATA chunk too large");
        if (offset == received_) {
            if (received_ + n > jpeg_size_) {
                reset_session();
                return send_error(f.seq, proto::ERR_SIZE_MISMATCH, "more data than announced in START");
            }
            memcpy(jpeg_ + received_, f.payload + 4, n);
            running_crc_.update(f.payload + 4, n);   // in-order chunks: CRC computed on the fly
            received_ += n;
            send_ack(f.seq, proto::ACK_OK);
        } else if (offset + n <= received_) {
            send_ack(f.seq, proto::ACK_OK);           // duplicate of a chunk we already have
        } else {
            send_ack(f.seq, proto::ACK_OUT_OF_ORDER);  // gap: PC resumes from received_
        }
    }

    void on_end(const proto::Frame& f) {
        if (state_ != RECEIVING) return send_error(f.seq, proto::ERR_BAD_STATE, "END without START");
        if (f.len != 4) return send_error(f.seq, proto::ERR_BAD_PAYLOAD, "END payload must be 4 bytes");
        proto::ByteReader r(f.payload, f.len);
        const uint32_t total = r.u32();
        if (total != jpeg_size_ || received_ != jpeg_size_) {
            const uint32_t got = received_;
            reset_session();
            return send_error(f.seq, proto::ERR_SIZE_MISMATCH, "received %u bytes, expected %u",
                              static_cast<unsigned>(got), static_cast<unsigned>(jpeg_size_));
        }
        if (running_crc_.value() != jpeg_crc_) {
            reset_session();
            return send_error(f.seq, proto::ERR_CRC_MISMATCH, "image CRC32 mismatch");
        }
        state_ = IDLE;   // no more DATA accepted; buffers are released by reset_session()
        hal_.show_status(Hal::ST_DETECTING, 0, 0.0f, nullptr);
        process_image(f.seq);
        reset_session();
    }

    // ------------------------------------------------------------------ pipeline
    static void* alloc_cb(size_t n, void* ctx) { return static_cast<Hal*>(ctx)->alloc_large(n); }
    static void free_cb(void* p, void* ctx) { static_cast<Hal*>(ctx)->release(p); }
    static void yield_cb(void* ctx) { static_cast<Hal*>(ctx)->yield(); }

    void process_image(uint16_t seq) {
        const uint32_t t_start = hal_.millis();
        send_stage(seq, proto::STAGE_VALIDATING);
        const jpeg::JpegInfo info = jpeg::parse_jpeg_info(jpeg_, jpeg_size_);
        if (!info.valid) return send_error(seq, info.error_code, "%s", info.error_text);
        if (info.width > APP_MAX_JPEG_DIMENSION || info.height > APP_MAX_JPEG_DIMENSION)
            return send_error(seq, proto::ERR_BAD_DIMENSIONS, "%ux%u exceeds the %u px limit", info.width,
                              info.height, static_cast<unsigned>(APP_MAX_JPEG_DIMENSION));

        const int S = engine_.input_size();
        int shift = jpeg::choose_scale_shift(info, S, APP_JPEG_MIN_DECODED_FACTOR);
        send_stage(seq, proto::STAGE_DECODING);
        const uint32_t t_dec = hal_.micros();
        const img::Allocator alloc = {alloc_cb, free_cb, &hal_};
        const jpeg::YieldHook hook = {yield_cb, &hal_};
        img::PilResizer resizer;
        bool done = false;
        const char* why = "decode failed";
        for (int attempt = 0; attempt < 2 && !done; ++attempt) {
            const uint16_t dw = jpeg::scaled_dim(info.width, shift);
            const uint16_t dh = jpeg::scaled_dim(info.height, shift);
            if (!resizer.begin(dw, dh, S, S, alloc)) {
                why = resizer.error();
                resizer.end();
                return send_error(seq, proto::ERR_NO_MEMORY, "resize buffers for %ux%u: %s", dw, dh, why);
            }
            const jpeg::DecodeStatus ds = jpeg::decode_jpeg_into(jpeg_, jpeg_size_, info, shift, resizer, hook);
            if (ds.ok && resizer.finish(model_rgb_)) {
                done = true;
                break;
            }
            why = ds.ok ? resizer.error() : ds.text;
            resizer.end();
            // A DCT-scaled decode that does not cover the expected size is retried at full size.
            if (!(ds.ok && shift > 0 && !info.progressive)) break;
            log(2, "scaled decode (1/%d) incomplete (%s), retrying at full resolution", 1 << shift, why);
            shift = 0;
        }
        resizer.end();
        if (!done) return send_error(seq, proto::ERR_DECODE_FAILED, "%s", why);
        const uint32_t decode_us = hal_.micros() - t_dec;
        hal_.release(jpeg_);   // the compressed image is no longer needed
        jpeg_ = nullptr;

        send_stage(seq, proto::STAGE_QUANTIZING);
        const uint32_t t_q = hal_.micros();
        quant_.apply(model_rgb_, engine_.input_data(), static_cast<size_t>(S) * S * 3);
        const uint32_t quantize_us = hal_.micros() - t_q;

        send_stage(seq, proto::STAGE_INFERENCE);
        const uint32_t t_inf = hal_.micros();
        if (!engine_.invoke()) return send_error(seq, proto::ERR_INFERENCE_FAILED, "Invoke() failed");
        const uint32_t inference_us = hal_.micros() - t_inf;

        send_stage(seq, proto::STAGE_POSTPROCESS);
        const uint32_t t_post = hal_.micros();
        if (!fomo::process(engine_.output_data(), engine_.grid(), engine_.classes(), engine_.out_scale(),
                           engine_.out_zero_point(), threshold_, S, engine_.cell(), info.width, info.height,
                           APP_MAX_REGIONS, fomo_))
            return send_error(seq, proto::ERR_INTERNAL, "post-processing failed (unexpected grid)");
        const uint32_t post_us = hal_.micros() - t_post;
        // Material of each region ("region <n> <class> <share>"), read by the PC app (sent before RESULT).
        for (int i = 0; i < fomo_.n_regions; ++i) {
            const int k = fomo_.regions[i].best_class;
            if (k > 0 && k < MODEL_NUM_CLASSES)
                log(1, "region %d %s %.2f", i + 1, MODEL_CLASS_NAMES[k], fomo_.regions[i].class_share);
        }

        if (flags_ & proto::START_FLAG_PREVIEW) {
            uint8_t hdr[5];
            proto::ByteWriter w(hdr, sizeof(hdr));
            w.u16(static_cast<uint16_t>(S));
            w.u16(static_cast<uint16_t>(S));
            w.u8(3);
            send_two_parts(proto::MSG_PREVIEW, seq, hdr, sizeof(hdr), model_rgb_, static_cast<size_t>(S) * S * 3);
        }

        fomo::ResultMeta meta;
        meta.jpeg_width = info.width;
        meta.jpeg_height = info.height;
        meta.decoded_width = jpeg::scaled_dim(info.width, shift);
        meta.decoded_height = jpeg::scaled_dim(info.height, shift);
        meta.scale_shift = static_cast<uint8_t>(shift);
        meta.flags = static_cast<uint8_t>((info.progressive ? proto::RESULT_FLAG_PROGRESSIVE : 0) |
                                          (info.components == 1 ? proto::RESULT_FLAG_GRAYSCALE : 0));
        meta.input_size = static_cast<uint8_t>(S);
        meta.decode_us = decode_us;
        meta.quantize_us = quantize_us;
        meta.inference_us = inference_us;
        meta.postprocess_us = post_us;
        const size_t len = fomo::encode_result(fomo_, meta, tx_buf_, sizeof(tx_buf_));
        if (!len) return send_error(seq, proto::ERR_INTERNAL, "result does not fit the TX buffer");
        send(proto::MSG_RESULT, seq, tx_buf_, len);
        const char* cls = (fomo_.best_class > 0 && fomo_.best_class < MODEL_NUM_CLASSES)
                              ? MODEL_CLASS_NAMES[fomo_.best_class] : nullptr;
        hal_.show_status(fomo_.n_cells > 0 ? Hal::ST_LITTER : Hal::ST_NO_LITTER, fomo_.n_cells, fomo_.max_p, cls);
        if (cls) log(1, "class %s share=%.2f cells=%d max_p=%.2f", cls, fomo_.best_class_share, fomo_.n_cells,
                     fomo_.max_p);

        uint8_t done_payload[4];
        proto::ByteWriter w(done_payload, sizeof(done_payload));
        w.u32(hal_.millis() - t_start);
        send(proto::MSG_DONE, seq, done_payload, w.size());
        // Jury metrics (temperature, memory) as a log line: "stats temp_c=.. heap_free=.. psram_free=.."
        uint32_t pt = 0, pf = 0, hf = 0;
        hal_.memory_stats(pt, pf, hf);
        log(1, "stats temp_c=%.1f heap_free=%u psram_free=%u psram_total=%u arena_used=%u", hal_.temperature_c(),
            static_cast<unsigned>(hf), static_cast<unsigned>(pf), static_cast<unsigned>(pt),
            static_cast<unsigned>(engine_.arena_used()));
    }

    // ------------------------------------------------------------------ session / replies
    void reset_session() {
        if (jpeg_) hal_.release(jpeg_);
        jpeg_ = nullptr;
        received_ = 0;
        state_ = IDLE;
    }

    void send(uint8_t type, uint16_t seq, const uint8_t* payload, size_t len) {
        HalSink sink = {hal_};
        proto::send_frame(sink, type, seq, payload, len);
    }

    // One frame whose payload is two separate buffers (avoids copying the preview image).
    void send_two_parts(uint8_t type, uint16_t seq, const uint8_t* a, size_t na, const uint8_t* b, size_t nb) {
        const size_t len = na + nb;
        if (len > 0xFFFFu) return;
        uint8_t hdr[proto::kHeaderSize] = {proto::kSof1, proto::kSof2, type, static_cast<uint8_t>(seq),
                                           static_cast<uint8_t>(seq >> 8), static_cast<uint8_t>(len),
                                           static_cast<uint8_t>(len >> 8)};
        proto::Crc32 c;
        c.update(hdr + 2, 5);
        c.update(a, na);
        c.update(b, nb);
        const uint32_t v = c.value();
        const uint8_t crc[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                                static_cast<uint8_t>(v >> 24)};
        hal_.write(hdr, sizeof(hdr));
        hal_.write(a, na);
        hal_.write(b, nb);
        hal_.write(crc, sizeof(crc));
    }

    void send_ack(uint16_t seq, uint8_t status) {
        uint8_t p[5];
        proto::ByteWriter w(p, sizeof(p));
        w.u32(received_);
        w.u8(status);
        send(proto::MSG_ACK, seq, p, w.size());
    }

    void send_stage(uint16_t seq, uint8_t stage) { send(proto::MSG_PROCESSING, seq, &stage, 1); }

    __attribute__((format(printf, 4, 5))) void send_error(uint16_t seq, uint16_t code, const char* fmt, ...) {
        uint8_t p[2 + 120];
        p[0] = static_cast<uint8_t>(code);
        p[1] = static_cast<uint8_t>(code >> 8);
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(reinterpret_cast<char*>(p + 2), sizeof(p) - 2, fmt, ap);
        va_end(ap);
        if (n < 0) n = 0;
        if (n > static_cast<int>(sizeof(p) - 3)) n = static_cast<int>(sizeof(p) - 3);
        send(proto::MSG_ERROR, seq, p, 2 + static_cast<size_t>(n));
        p[2 + n] = 0;
        hal_.show_status(Hal::ST_ERROR, 0, 0.0f, reinterpret_cast<const char*>(p + 2));
    }

    __attribute__((format(printf, 3, 4))) void log(uint8_t level, const char* fmt, ...) {
        uint8_t p[1 + 160];
        p[0] = level;
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(reinterpret_cast<char*>(p + 1), sizeof(p) - 1, fmt, ap);
        va_end(ap);
        if (n < 0) n = 0;
        if (n > static_cast<int>(sizeof(p) - 2)) n = static_cast<int>(sizeof(p) - 2);
        send(proto::MSG_LOG, 0, p, 1 + static_cast<size_t>(n));
    }

    void send_ready(uint16_t seq) {
        uint32_t psram_total = 0, psram_free = 0, heap_free = 0;
        hal_.memory_stats(psram_total, psram_free, heap_free);
        uint8_t p[64 + 112];
        proto::ByteWriter w(p, sizeof(p));
        const bool ok = ready();
        w.u8(proto::kProtocolVersion);
        w.u8(APP_FW_MAJOR);
        w.u8(APP_FW_MINOR);
        w.u8(APP_FW_PATCH);
        w.u8(ok ? 1 : 0);
        w.u16(static_cast<uint16_t>(MODEL_INPUT_SIZE));
        w.u8(3);
        w.u8(static_cast<uint8_t>(MODEL_GRID));
        w.u8(static_cast<uint8_t>(MODEL_CELL));
        w.u8(static_cast<uint8_t>(MODEL_NUM_CLASSES));
        w.f32(ok ? engine_.in_scale() : 0.0f);
        w.i32(ok ? engine_.in_zero_point() : 0);
        w.f32(ok ? engine_.out_scale() : 0.0f);
        w.i32(ok ? engine_.out_zero_point() : 0);
        w.f32(APP_DEFAULT_THRESHOLD);
        w.u32(APP_MAX_JPEG_BYTES);
        w.u16(APP_MAX_CHUNK);
        w.u32(static_cast<uint32_t>(engine_.arena_size()));
        w.u32(static_cast<uint32_t>(engine_.arena_used()));
        w.u32(psram_total);
        w.u32(psram_free);
        w.u32(heap_free);
        w.str(ok ? engine_.status() : (boot_error_ ? boot_error_ : engine_.status()));
        send(proto::MSG_READY, seq, p, w.size());
    }

    Hal& hal_;
    InferenceEngine& engine_;
    Parser parser_;
    State state_ = IDLE;
    const char* boot_error_ = nullptr;

    uint8_t* jpeg_ = nullptr;
    uint32_t jpeg_size_ = 0;
    uint32_t jpeg_crc_ = 0;
    uint32_t received_ = 0;
    proto::Crc32 running_crc_;
    float threshold_ = APP_DEFAULT_THRESHOLD;
    uint8_t flags_ = 0;
    uint32_t last_rx_ms_ = 0;
    uint32_t last_byte_ms_ = 0;

    uint8_t* model_rgb_ = nullptr;   // model input before quantization (S*S*3)
    img::InputQuantizer quant_;
    fomo::Output fomo_;
    uint8_t tx_buf_[16384];   // RESULT: up to 20x20 = 400 cells x 28 B + grid + regions
};
