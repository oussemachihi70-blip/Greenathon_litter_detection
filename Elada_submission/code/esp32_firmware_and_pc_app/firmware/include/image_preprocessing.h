// Image preprocessing that reproduces the training pipeline:
//
//   PIL: Image.open(path).convert("RGB").resize((S, S), Image.Resampling.BILINEAR)
//        -> float32 pixels 0..255 -> model (its first layer is Rescaling(1/255))
//
// 1) Resize: exact re-implementation of Pillow's 8-bit "BILINEAR" resampling
//    (libImaging/Resample.c): triangle filter whose support grows with the down-scaling
//    factor (i.e. antialiased), coefficients in 22-bit fixed point, two separable passes with
//    the intermediate result rounded to uint8. The pass order follows Pillow's rule: vertical
//    first only when the height shrinks by more than twice the width reduction. Given the same
//    decoded pixels the output is bit-identical to Pillow 13 (tests/test_firmware_host.py).
//    The image is stretched to S x S (aspect ratio NOT preserved), exactly like training.
//
// 2) Streaming: decoded pixels arrive block by block from the JPEG decoder (MCU strips).
//    Each block is folded immediately into per-row horizontal accumulators; a row is
//    finished as soon as all its pixels have arrived and is then folded into the vertical
//    accumulators. The full decoded image is never stored, so large JPEGs fit in memory.
//
// 3) Quantization: the TFLite input tensor is INT8 with (scale, zero_point) read from the
//    model at run time. For this model scale = 1.0 and zero_point = -128, i.e. the
//    Rescaling(1/255) layer was folded into the first convolution and the INT8 input holds
//    raw pixel values: q = pixel - 128. Do NOT divide by 255 on the device.
//
// Portable C++ (no Arduino dependency).
#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace img {

enum PixelFormat : uint8_t {
    PIX_RGB565_LE = 0,   // uint16 per pixel: R[15:11] G[10:5] B[4:0] (JPEGDEC RGB565_LITTLE_ENDIAN)
    PIX_GRAY8 = 1,       // uint8 per pixel, replicated to R=G=B (like PIL convert("RGB") on "L")
    PIX_RGB888 = 2,      // 3 x uint8 per pixel, R G B order
};

// Memory provider, so large tables can be placed in PSRAM on the ESP32.
struct Allocator {
    void* (*alloc)(size_t bytes, void* ctx);
    void (*release)(void* p, void* ctx);
    void* ctx;
    void* get(size_t n) const { return alloc(n, ctx); }
    void put(void* p) const {
        if (p) release(p, ctx);
    }
};

static const int kPrecisionBits = 32 - 8 - 2;   // 22, as in Pillow
static const int32_t kHalf = 1 << (kPrecisionBits - 1);

static inline uint8_t clip8(int32_t v) {
    // Pillow: clip8_lookups[v >> PRECISION_BITS]. Accumulators are never negative here
    // (bilinear weights are >= 0 and start at +0.5), so only the upper bound matters.
    const int32_t s = v >> kPrecisionBits;
    return static_cast<uint8_t>(s < 0 ? 0 : (s > 255 ? 255 : s));
}

static inline double bilinear_filter(double x) {
    if (x < 0.0) x = -x;
    return x < 1.0 ? 1.0 - x : 0.0;
}

// Pillow coefficients for one axis, stored "inverted": for each SOURCE index the list of
// (output index, fixed-point weight) pairs it contributes to (CSR layout).
struct AxisTable {
    int in_size = 0;
    int out_size = 0;
    uint32_t* offsets = nullptr;     // in_size + 1
    uint16_t* out_index = nullptr;   // n_entries
    int32_t* weight = nullptr;       // n_entries
    uint32_t n_entries = 0;

    void release(const Allocator& a) {
        a.put(offsets);
        a.put(out_index);
        a.put(weight);
        offsets = nullptr;
        out_index = nullptr;
        weight = nullptr;
        n_entries = 0;
    }

    // Port of Pillow precompute_coeffs() + normalize_coeffs_8bpc() for box = (0, in_size).
    bool build(int in, int out, const Allocator& a) {
        release(a);
        if (in <= 0 || out <= 0 || out > 0xFFFF) return false;
        in_size = in;
        out_size = out;
        const double scale = static_cast<double>(static_cast<float>(in) - 0.0f) / out;
        const double filterscale = scale < 1.0 ? 1.0 : scale;
        const double support = 1.0 * filterscale;   // bilinear support = 1.0
        const int ksize = static_cast<int>(ceil(support)) * 2 + 1;

        int32_t* kk = static_cast<int32_t*>(a.get(sizeof(int32_t) * static_cast<size_t>(out) * ksize));
        int* xmins = static_cast<int*>(a.get(sizeof(int) * out));
        int* counts = static_cast<int*>(a.get(sizeof(int) * out));
        double* k = static_cast<double*>(a.get(sizeof(double) * ksize));
        offsets = static_cast<uint32_t*>(a.get(sizeof(uint32_t) * (static_cast<size_t>(in) + 1)));
        bool ok = kk && xmins && counts && k && offsets;
        if (ok) {
            memset(offsets, 0, sizeof(uint32_t) * (static_cast<size_t>(in) + 1));
            for (int xx = 0; xx < out; ++xx) {
                const double center = 0.0 + (xx + 0.5) * scale;
                const double ss = 1.0 / filterscale;
                int xmin = static_cast<int>(center - support + 0.5);
                if (xmin < 0) xmin = 0;
                int xmax = static_cast<int>(center + support + 0.5);
                if (xmax > in) xmax = in;
                xmax -= xmin;
                double ww = 0.0;
                for (int x = 0; x < xmax; ++x) {
                    const double w = bilinear_filter((x + xmin - center + 0.5) * ss);
                    k[x] = w;
                    ww += w;
                }
                for (int x = 0; x < xmax; ++x) {
                    if (ww != 0.0) k[x] /= ww;
                    const double v = k[x] * (1 << kPrecisionBits);
                    kk[xx * ksize + x] = static_cast<int32_t>(v < 0 ? -0.5 + v : 0.5 + v);
                    offsets[xmin + x + 1] += 1;   // count contributions per source index
                }
                xmins[xx] = xmin;
                counts[xx] = xmax;
            }
            for (int x = 0; x < in; ++x) offsets[x + 1] += offsets[x];   // prefix sum
            n_entries = offsets[in];
            out_index = static_cast<uint16_t*>(a.get(sizeof(uint16_t) * (n_entries ? n_entries : 1)));
            weight = static_cast<int32_t*>(a.get(sizeof(int32_t) * (n_entries ? n_entries : 1)));
            ok = out_index && weight;
            if (ok) {
                // Fill using a per-source cursor (reuse 'counts' storage is not possible: sizes
                // differ), so walk outputs in order; entries for a source stay sorted by output.
                uint32_t* cursor = static_cast<uint32_t*>(a.get(sizeof(uint32_t) * in));
                ok = cursor != nullptr;
                if (ok) {
                    memcpy(cursor, offsets, sizeof(uint32_t) * in);
                    for (int xx = 0; xx < out; ++xx) {
                        for (int x = 0; x < counts[xx]; ++x) {
                            const int src = xmins[xx] + x;
                            const uint32_t slot = cursor[src]++;
                            out_index[slot] = static_cast<uint16_t>(xx);
                            weight[slot] = kk[xx * ksize + x];
                        }
                    }
                    a.put(cursor);
                }
            }
        }
        a.put(kk);
        a.put(xmins);
        a.put(counts);
        a.put(k);
        if (!ok) release(a);
        return ok;
    }
};

// Streaming Pillow-exact BILINEAR resizer: src_w x src_h -> dst_w x dst_h, RGB.
class PilResizer {
public:
    static const int kRowSlots = 32;   // rows that may be "in progress" at the same time

    PilResizer() {}
    ~PilResizer() { end(); }

    // Allocates every table and accumulator. Returns false on allocation failure.
    bool begin(int src_w, int src_h, int dst_w, int dst_h, const Allocator& a) {
        end();
        alloc_ = a;
        have_alloc_ = true;
        error_ = nullptr;
        if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return fail("bad dimensions");
        src_w_ = src_w;
        src_h_ = src_h;
        dst_w_ = dst_w;
        dst_h_ = dst_h;
        if (!htab_.build(src_w, dst_w, a) || !vtab_.build(src_h, dst_h, a)) return fail("out of memory (tables)");
        // Pillow ImagingResampleInner(): horizontal_first =
        //   !((in_h - out_h) > 0 && (in_h - out_h) > (in_w - out_w) * 2)
        horizontal_first_ = !((src_h - dst_h) > 0 && (src_h - dst_h) > (src_w - dst_w) * 2);
        row_filled_ = static_cast<int32_t*>(a.get(sizeof(int32_t) * src_h));
        if (!row_filled_) return fail("out of memory (row counters)");
        memset(row_filled_, 0, sizeof(int32_t) * src_h);
        if (horizontal_first_) {
            // per open source row: dst_w horizontal sums; then dst_h x dst_w vertical sums
            const size_t row_acc = static_cast<size_t>(dst_w) * 3;
            slot_acc_ = static_cast<int32_t*>(a.get(sizeof(int32_t) * row_acc * kRowSlots));
            vacc_ = static_cast<int32_t*>(a.get(sizeof(int32_t) * row_acc * dst_h));
            inter_ = static_cast<uint8_t*>(a.get(row_acc));
            if (!slot_acc_ || !vacc_ || !inter_) return fail("out of memory (accumulators)");
            for (size_t i = 0; i < row_acc * kRowSlots; ++i) slot_acc_[i] = kHalf;
            for (size_t i = 0; i < row_acc * dst_h; ++i) vacc_[i] = kHalf;
            for (int s = 0; s < kRowSlots; ++s) slot_row_[s] = -1;
        } else {
            // vertical sums at full source width (dst_h x src_w), horizontal pass in finish()
            const size_t n = static_cast<size_t>(dst_h) * src_w * 3;
            vacc_ = static_cast<int32_t*>(a.get(sizeof(int32_t) * n));
            inter_ = static_cast<uint8_t*>(a.get(static_cast<size_t>(src_w) * 3));
            hsum_ = static_cast<int32_t*>(a.get(sizeof(int32_t) * static_cast<size_t>(dst_w) * 3));
            if (!vacc_ || !inter_ || !hsum_) return fail("out of memory (accumulators)");
            for (size_t i = 0; i < n; ++i) vacc_[i] = kHalf;
        }
        rows_done_ = 0;
        return true;
    }

    // Adds a block of decoded pixels covering columns [x, x+w) and rows [y, y+h).
    // 'stride' is the distance between rows in pixels. Rows must be completed in an order
    // that keeps at most kRowSlots rows open (true for MCU-strip decoders such as JPEGDEC).
    bool add_block(int x, int y, int w, int h, int stride, PixelFormat fmt, const void* pixels) {
        if (error_) return false;
        if (w <= 0 || h <= 0) return true;
        if (x < 0 || y < 0 || x + w > src_w_ || y + h > src_h_ || stride < w || !pixels)
            return fail("block outside the decoded image");
        for (int r = 0; r < h; ++r) {
            const int row = y + r;
            if (row_filled_[row] + w > src_w_) return fail("pixels delivered twice");
            const size_t row_off = static_cast<size_t>(r) * stride;
            if (horizontal_first_) {
                const int slot = row % kRowSlots;
                if (slot_row_[slot] != row) {
                    if (slot_row_[slot] != -1) return fail("decoder delivered rows out of order");
                    slot_row_[slot] = row;
                }
                int32_t* acc = slot_acc_ + static_cast<size_t>(slot) * dst_w_ * 3;
                for (int c = 0; c < w; ++c) {
                    uint8_t rgb[3];
                    read_pixel(fmt, pixels, row_off + c, rgb);
                    const int sx = x + c;
                    for (uint32_t k = htab_.offsets[sx]; k < htab_.offsets[sx + 1]; ++k) {
                        int32_t* a = acc + htab_.out_index[k] * 3;
                        const int32_t wt = htab_.weight[k];
                        a[0] += rgb[0] * wt;
                        a[1] += rgb[1] * wt;
                        a[2] += rgb[2] * wt;
                    }
                }
                row_filled_[row] += w;
                if (row_filled_[row] == src_w_) finish_row(slot, row);
            } else {
                // vertical pass first: each pixel goes straight into the output rows it feeds
                for (int c = 0; c < w; ++c) {
                    uint8_t rgb[3];
                    read_pixel(fmt, pixels, row_off + c, rgb);
                    const size_t col = static_cast<size_t>(x + c) * 3;
                    for (uint32_t k = vtab_.offsets[row]; k < vtab_.offsets[row + 1]; ++k) {
                        int32_t* a = vacc_ + static_cast<size_t>(vtab_.out_index[k]) * src_w_ * 3 + col;
                        const int32_t wt = vtab_.weight[k];
                        a[0] += rgb[0] * wt;
                        a[1] += rgb[1] * wt;
                        a[2] += rgb[2] * wt;
                    }
                }
                row_filled_[row] += w;
                if (row_filled_[row] == src_w_) ++rows_done_;
            }
        }
        return true;
    }

    // Writes dst_w*dst_h*3 RGB bytes. Fails if some rows never arrived.
    bool finish(uint8_t* out_rgb) {
        if (error_) return false;
        if (rows_done_ != src_h_) return fail("incomplete image (missing rows or columns)");
        if (horizontal_first_) {
            const size_t n = static_cast<size_t>(dst_w_) * dst_h_ * 3;
            for (size_t i = 0; i < n; ++i) out_rgb[i] = clip8(vacc_[i]);
            return true;
        }
        // vertical-first: round each vertical row to uint8, then horizontal pass
        for (int oy = 0; oy < dst_h_; ++oy) {
            const int32_t* v = vacc_ + static_cast<size_t>(oy) * src_w_ * 3;
            for (int i = 0; i < src_w_ * 3; ++i) inter_[i] = clip8(v[i]);
            uint8_t* o = out_rgb + static_cast<size_t>(oy) * dst_w_ * 3;
            // accumulate per output column via the inverted horizontal table
            int32_t* hsum = hsum_;
            for (int i = 0; i < dst_w_ * 3; ++i) hsum[i] = kHalf;
            for (int sx = 0; sx < src_w_; ++sx) {
                const uint8_t* p = inter_ + static_cast<size_t>(sx) * 3;
                for (uint32_t k = htab_.offsets[sx]; k < htab_.offsets[sx + 1]; ++k) {
                    int32_t* a = hsum + htab_.out_index[k] * 3;
                    const int32_t wt = htab_.weight[k];
                    a[0] += p[0] * wt;
                    a[1] += p[1] * wt;
                    a[2] += p[2] * wt;
                }
            }
            for (int i = 0; i < dst_w_ * 3; ++i) o[i] = clip8(hsum[i]);
        }
        return true;
    }

    void end() {
        if (!have_alloc_) return;
        htab_.release(alloc_);
        vtab_.release(alloc_);
        alloc_.put(slot_acc_);
        alloc_.put(vacc_);
        alloc_.put(inter_);
        alloc_.put(row_filled_);
        alloc_.put(hsum_);
        row_filled_ = nullptr;
        hsum_ = nullptr;
        slot_acc_ = nullptr;
        vacc_ = nullptr;
        inter_ = nullptr;
        have_alloc_ = false;
    }

    int rows_done() const { return rows_done_; }
    bool horizontal_first() const { return horizontal_first_; }
    const char* error() const { return error_; }

private:
    static inline void read_pixel(PixelFormat fmt, const void* pixels, size_t index, uint8_t rgb[3]) {
        switch (fmt) {
            case PIX_RGB565_LE: {
                const uint16_t p = static_cast<const uint16_t*>(pixels)[index];
                const uint8_t r5 = static_cast<uint8_t>((p >> 11) & 0x1F);
                const uint8_t g6 = static_cast<uint8_t>((p >> 5) & 0x3F);
                const uint8_t b5 = static_cast<uint8_t>(p & 0x1F);
                rgb[0] = static_cast<uint8_t>((r5 << 3) | (r5 >> 2));
                rgb[1] = static_cast<uint8_t>((g6 << 2) | (g6 >> 4));
                rgb[2] = static_cast<uint8_t>((b5 << 3) | (b5 >> 2));
                break;
            }
            case PIX_GRAY8: {
                const uint8_t v = static_cast<const uint8_t*>(pixels)[index];
                rgb[0] = rgb[1] = rgb[2] = v;
                break;
            }
            case PIX_RGB888:
            default: {
                const uint8_t* p = static_cast<const uint8_t*>(pixels) + index * 3;
                rgb[0] = p[0];
                rgb[1] = p[1];
                rgb[2] = p[2];
                break;
            }
        }
    }

    void finish_row(int slot, int row) {
        int32_t* acc = slot_acc_ + static_cast<size_t>(slot) * dst_w_ * 3;
        const int n = dst_w_ * 3;
        for (int i = 0; i < n; ++i) {
            inter_[i] = clip8(acc[i]);   // Pillow rounds the horizontal pass to uint8
            acc[i] = kHalf;              // reset for the next row using this slot
        }
        for (uint32_t k = vtab_.offsets[row]; k < vtab_.offsets[row + 1]; ++k) {
            int32_t* v = vacc_ + static_cast<size_t>(vtab_.out_index[k]) * n;
            const int32_t wt = vtab_.weight[k];
            for (int i = 0; i < n; ++i) v[i] += inter_[i] * wt;
        }
        slot_row_[slot] = -1;
        ++rows_done_;
    }

    bool fail(const char* why) {
        if (!error_) error_ = why;
        return false;
    }

    Allocator alloc_ = {nullptr, nullptr, nullptr};
    bool have_alloc_ = false;
    const char* error_ = nullptr;
    int src_w_ = 0, src_h_ = 0, dst_w_ = 0, dst_h_ = 0;
    AxisTable htab_, vtab_;
    int32_t* slot_acc_ = nullptr;
    int32_t* vacc_ = nullptr;
    uint8_t* inter_ = nullptr;
    int32_t* row_filled_ = nullptr;   // pixels received per source row
    int32_t* hsum_ = nullptr;         // vertical-first mode: one output row of horizontal sums
    bool horizontal_first_ = true;
    int slot_row_[kRowSlots];
    int rows_done_ = 0;
};

// INT8 input quantization with the tensor's real parameters: q = round(v / scale) + zp.
class InputQuantizer {
public:
    void build(float scale, int zero_point) {
        for (int v = 0; v < 256; ++v) {
            long q = lroundf(static_cast<float>(v) / scale) + zero_point;
            if (q < -128) q = -128;
            if (q > 127) q = 127;
            lut_[v] = static_cast<int8_t>(q);
        }
    }
    void apply(const uint8_t* rgb, int8_t* out, size_t n) const {
        for (size_t i = 0; i < n; ++i) out[i] = lut_[rgb[i]];
    }
    int8_t lut(uint8_t v) const { return lut_[v]; }

private:
    int8_t lut_[256] = {0};
};

}  // namespace img
