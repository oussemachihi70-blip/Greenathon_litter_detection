// JPEG validation + streaming decode into the resizer.
//
// * parse_jpeg_info(): walks the JPEG markers (portable, unit-tested on the PC) to validate
//   the file BEFORE decoding: SOI present, frame type, 8-bit precision, 1 or 3 components,
//   dimensions. Rejects formats the decoder cannot handle with a clear error.
// * decode_jpeg_into(): on the ESP32 uses JPEGDEC (Larry Bank, Arduino Library Manager
//   "JPEGDEC"). Pixels are delivered MCU strip by MCU strip to img::PilResizer, so the full
//   decoded image is never stored.
//
// JPEGDEC facts this code relies on (checked in JPEGDEC 1.8.x sources):
//   - pixel type RGB565_LITTLE_ENDIAN = R[15:11] G[10:5] B[4:0]; EIGHT_BIT_GRAYSCALE = 1 byte
//   - JPEGDRAW: x, y, iWidth (row pitch), iWidthUsed (valid columns), iHeight, iBpp, pPixels, pUser
//   - JPEG_SCALE_HALF/QUARTER/EIGHTH decode at ceil(size / 2^n)
//   - progressive JPEGs: only the first scan is decoded, forced to 1/8 size (DC only)
//   - returning 0 from the draw callback stops decoding without setting an error
//   - openRAM() resets the decoder state, so setPixelType()/setUserPointer() come after it
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "image_preprocessing.h"
#include "serial_protocol.h"

namespace jpeg {

struct JpegInfo {
    bool valid = false;
    uint16_t error_code = 0;          // proto::ErrorCode when !valid
    const char* error_text = "";
    uint16_t width = 0;
    uint16_t height = 0;
    uint8_t components = 0;           // 1 = grayscale, 3 = YCbCr
    uint8_t precision = 0;
    uint8_t sof_marker = 0;           // 0xC0 baseline, 0xC2 progressive, ...
    bool progressive = false;
};

static inline uint16_t be16(const uint8_t* p) { return static_cast<uint16_t>((p[0] << 8) | p[1]); }

static inline JpegInfo fail_info(uint16_t code, const char* text) {
    JpegInfo i;
    i.valid = false;
    i.error_code = code;
    i.error_text = text;
    return i;
}

static inline bool is_sof_marker(uint8_t m) {
    return (m >= 0xC0 && m <= 0xCF) && m != 0xC4 && m != 0xC8 && m != 0xCC;
}

// Walks the marker segments up to the frame header (SOFn). Never reads past 'len'.
static inline JpegInfo parse_jpeg_info(const uint8_t* d, size_t len) {
    if (!d || len < 4 || d[0] != 0xFF || d[1] != 0xD8) return fail_info(proto::ERR_NOT_JPEG, "missing JPEG SOI marker (not a JPEG file)");
    size_t i = 2;
    while (i < len) {
        // Find the next marker prefix (tolerate stray bytes like libjpeg does).
        while (i < len && d[i] != 0xFF) ++i;
        while (i < len && d[i] == 0xFF) ++i;   // fill bytes
        if (i >= len) break;
        const uint8_t m = d[i++];
        if (m == 0x00) continue;                                  // stuffed byte, not a marker
        if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;   // no length field
        if (m == 0xD9) return fail_info(proto::ERR_NOT_JPEG, "end of image before any frame header");
        if (i + 2 > len) break;
        const uint16_t seg = be16(d + i);
        if (seg < 2 || i + seg > len) return fail_info(proto::ERR_DECODE_FAILED, "truncated JPEG header segment");
        if (is_sof_marker(m)) {
            if (seg < 8) return fail_info(proto::ERR_DECODE_FAILED, "frame header too short");
            JpegInfo info;
            info.sof_marker = m;
            info.precision = d[i + 2];
            info.height = be16(d + i + 3);
            info.width = be16(d + i + 5);
            info.components = d[i + 7];
            info.progressive = (m == 0xC2);
            if (m != 0xC0 && m != 0xC2) {
                // C1 extended sequential, C3 lossless, C5-C7 hierarchical, C9-CF arithmetic coding
                return fail_info(proto::ERR_UNSUPPORTED_JPEG,
                                 "unsupported JPEG type (only baseline and progressive Huffman JPEGs)");
            }
            if (info.precision != 8) return fail_info(proto::ERR_UNSUPPORTED_JPEG, "only 8-bit JPEGs are supported");
            if (info.components != 1 && info.components != 3)
                return fail_info(proto::ERR_UNSUPPORTED_JPEG, "only grayscale or YCbCr JPEGs (no CMYK)");
            if (info.width == 0 || info.height == 0)
                return fail_info(proto::ERR_BAD_DIMENSIONS, "JPEG width/height is zero");
            info.valid = true;
            return info;
        }
        if (m == 0xDA) return fail_info(proto::ERR_NOT_JPEG, "scan data before any frame header");
        i += seg;
    }
    return fail_info(proto::ERR_NOT_JPEG, "no JPEG frame header found (truncated file?)");
}

static inline uint16_t scaled_dim(uint16_t v, int shift) {
    return static_cast<uint16_t>((static_cast<uint32_t>(v) + (1u << shift) - 1u) >> shift);
}

// Largest DCT down-scaling (0..3 => 1, 1/2, 1/4, 1/8) that keeps the decoded image at least
// min_factor x the model input on both axes. Progressive JPEGs are always 1/8 (JPEGDEC limit).
static inline int choose_scale_shift(const JpegInfo& info, int model_size, int min_factor) {
    if (info.progressive) return 3;
    if (min_factor <= 0) return 0;
    const uint32_t need = static_cast<uint32_t>(min_factor) * static_cast<uint32_t>(model_size);
    for (int s = 3; s >= 1; --s) {
        if (scaled_dim(info.width, s) >= need && scaled_dim(info.height, s) >= need) return s;
    }
    return 0;
}

// Called regularly during long decodes so the RTOS can run (watchdog, USB).
struct YieldHook {
    void (*fn)(void* ctx);
    void* ctx;
};

struct DecodeStatus {
    bool ok = false;
    bool incomplete = false;   // decoder finished but the resizer is missing pixels
    const char* text = "";
};

}  // namespace jpeg

// decode_jpeg_into(data, len, info, shift, resizer, hook):
// decodes 'data' at 1/2^shift and streams the pixels into 'resizer' (already begun with the
// scaled dimensions). ESP32 implementation below; PC test build in tests/host/host_jpeg.h.
#if defined(ARDUINO)
// ============================================================== ESP32 implementation (JPEGDEC)
#include <Arduino.h>
#include <JPEGDEC.h>

#include "app_config.h"

namespace jpeg {

struct JpegdecContext {
    img::PilResizer* resizer;
    YieldHook hook;
    uint32_t last_yield_ms;
    bool failed;
};

static int jpegdec_draw(JPEGDRAW* d) {
    JpegdecContext* ctx = static_cast<JpegdecContext*>(d->pUser);
    img::PixelFormat fmt;
    if (d->iBpp == 16) {
        fmt = img::PIX_RGB565_LE;
    } else if (d->iBpp == 8) {
        fmt = img::PIX_GRAY8;
    } else {
        ctx->failed = true;
        return 0;
    }
    if (!ctx->resizer->add_block(d->x, d->y, d->iWidthUsed, d->iHeight, d->iWidth, fmt, d->pPixels)) {
        ctx->failed = true;
        return 0;   // stops JPEGDEC
    }
    const uint32_t now = static_cast<uint32_t>(millis());
    if (ctx->hook.fn && now - ctx->last_yield_ms >= APP_YIELD_INTERVAL_MS) {
        ctx->hook.fn(ctx->hook.ctx);
        ctx->last_yield_ms = now;
    }
    return 1;
}

inline DecodeStatus decode_jpeg_into(const uint8_t* data, size_t len, const JpegInfo& info, int shift,
                                     img::PilResizer& resizer, const YieldHook& hook) {
    // JPEGDEC holds ~20 KB of state: keep one instance for the whole program.
    static JPEGDEC decoder;
    DecodeStatus st;
    JpegdecContext ctx = {&resizer, hook, static_cast<uint32_t>(millis()), false};
    if (!decoder.openRAM(const_cast<uint8_t*>(data), static_cast<int>(len), jpegdec_draw)) {
        st.text = "JPEGDEC could not open the image";
        return st;
    }
    // Grayscale JPEGs keep full 8-bit precision; colour JPEGs use RGB565 (JPEGDEC output).
    decoder.setPixelType(info.components == 1 ? EIGHT_BIT_GRAYSCALE : RGB565_LITTLE_ENDIAN);
    decoder.setUserPointer(&ctx);
    const int options = shift == 1 ? JPEG_SCALE_HALF : shift == 2 ? JPEG_SCALE_QUARTER : shift == 3 ? JPEG_SCALE_EIGHTH : 0;
    const int rc = decoder.decode(0, 0, options);
    const int err = decoder.getLastError();
    decoder.close();
    if (ctx.failed) {
        st.text = resizer.error() ? resizer.error() : "unexpected pixel format from JPEGDEC";
        return st;
    }
    if (rc != 1 || err != JPEG_SUCCESS) {
        st.text = err == JPEG_UNSUPPORTED_FEATURE ? "JPEGDEC: unsupported JPEG feature"
                : err == JPEG_INVALID_FILE        ? "JPEGDEC: invalid or corrupted JPEG"
                : err == JPEG_ERROR_MEMORY        ? "JPEGDEC: out of memory"
                                                  : "JPEGDEC: decode error";
        return st;
    }
    st.ok = true;
    return st;
}

}  // namespace jpeg
#else
#include "host_jpeg.h"   // tests/host: JPEGDEC emulator used by the PC test build
#endif
