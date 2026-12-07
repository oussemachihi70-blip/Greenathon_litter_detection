// FOMO post-processing: the model outputs a grid of class probabilities, not boxes.
//
// For every cell: dequantize background and litter probabilities with the output tensor's
// (scale, zero_point), keep cells whose litter probability >= threshold, and map the cell to
// original JPEG coordinates. Adjacent positive cells (8-neighbourhood) are grouped into
// APPROXIMATE regions for display only: they are not bounding boxes predicted by the model and
// their edges are only as precise as the 8x8-pixel grid.
//
// Portable C++ (unit-tested on the PC).
#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "serial_protocol.h"

namespace fomo {

static const int kMaxGrid = 32;              // up to 256x256 input / 8
static const int kMaxCells = kMaxGrid * kMaxGrid;
static const int kMaxRegions = 32;
static const int kMaxClasses = 16;

struct CellOut {
    uint8_t gx, gy;
    int8_t q_litter, q_background;
    float p_litter, p_background;
    uint16_t x0, y0, x1, y1;   // original JPEG pixels, end exclusive
    uint16_t cx, cy;
};

struct RegionOut {
    uint8_t gx0, gy0, gx1, gy1;   // inclusive grid bounds
    uint16_t n_cells;
    float max_p, mean_p;
    float centroid_x, centroid_y;  // original pixels, weighted by p_litter
    uint16_t x0, y0, x1, y1;
    int8_t best_class;      // multi-class model: dominant class index (MODEL_CLASS_NAMES), -1 otherwise
    float class_share;      // share of the region's class probability mass held by best_class
};

struct Output {
    int grid = 0;
    int cell = 0;
    float threshold = 0.5f;
    float out_scale = 0.0f;
    int32_t out_zero_point = 0;
    float max_p = 0.0f;
    int n_cells = 0;
    CellOut cells[kMaxCells];
    int n_regions = 0;
    RegionOut regions[kMaxRegions];
    int8_t grid_q[kMaxCells];
    // Multi-class models (background + N classes): probability mass of each class summed over the
    // positive cells; best_class = dominant litter class (index into MODEL_CLASS_NAMES), -1 if none.
    float class_score[kMaxClasses];
    int best_class = -1;
    float best_class_share = 0.0f;
};

// Model pixel u (0..S) -> original pixel; the model input is the JPEG stretched to S x S.
static inline uint16_t map_coord(uint32_t model_px, uint32_t model_size, uint32_t original) {
    return static_cast<uint16_t>((model_px * original) / model_size);
}

// out_tensor: [1, grid, grid, num_classes] INT8, class 0 = background, classes 1.. = litter
// (binary model: 1 = litter; multi-class model: litter probability = 1 - P(background)).
static inline bool process(const int8_t* out_tensor, int grid, int num_classes, float scale, int32_t zp,
                           float threshold, int model_size, int cell, uint32_t img_w, uint32_t img_h,
                           int max_regions, Output& o) {
    if (grid <= 0 || grid > kMaxGrid || num_classes < 2 || num_classes > kMaxClasses || model_size <= 0)
        return false;
    const bool multi = num_classes > 2;
    for (int k = 0; k < kMaxClasses; ++k) o.class_score[k] = 0.0f;
    o.best_class = -1;
    o.best_class_share = 0.0f;
    if (max_regions > kMaxRegions) max_regions = kMaxRegions;
    o.grid = grid;
    o.cell = cell;
    o.threshold = threshold;
    // A TFLite SOFTMAX INT8 output is always quantized with scale 1/256, zero_point -128.
    // Any other quantization means the model ends with raw logits (no Softmax layer), so a
    // 2-class softmax is applied here and the grid is re-encoded as (1/256, -128) probabilities.
    const bool logits = !(fabsf(scale - (1.0f / 256.0f)) < 1e-6f && zp == -128);
    o.out_scale = logits ? (1.0f / 256.0f) : scale;
    o.out_zero_point = logits ? -128 : zp;
    o.max_p = 0.0f;
    o.n_cells = 0;
    o.n_regions = 0;
    static float p_l[kMaxCells];         // static: too big for the 8 KB loop-task stack at 32x32
    const uint32_t S = static_cast<uint32_t>(model_size);
    for (int gy = 0; gy < grid; ++gy) {
        for (int gx = 0; gx < grid; ++gx) {
            const int c = gy * grid + gx;
            const int8_t q_b = out_tensor[c * num_classes + 0];
            const int8_t q_l = out_tensor[c * num_classes + 1];
            float pl = static_cast<float>(q_l - zp) * scale;
            float pb = static_cast<float>(q_b - zp) * scale;
            if (multi) {
                // softmax output over background + classes: litter = everything but background
                pl = 1.0f - pb;
                long q = lroundf(pl * 256.0f) - 128;
                o.grid_q[c] = static_cast<int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
            } else if (logits) {
                pl = 1.0f / (1.0f + expf(pb - pl));   // softmax over {background, litter}
                pb = 1.0f - pl;
                long q = lroundf(pl * 256.0f) - 128;
                o.grid_q[c] = static_cast<int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
            } else {
                o.grid_q[c] = q_l;
            }
            p_l[c] = pl;
            if (pl > o.max_p) o.max_p = pl;
            if (pl >= threshold) {
                CellOut& co = o.cells[o.n_cells++];
                co.gx = static_cast<uint8_t>(gx);
                co.gy = static_cast<uint8_t>(gy);
                co.q_litter = o.grid_q[c];
                co.q_background = q_b;
                if (multi) {
                    for (int k = 1; k < num_classes; ++k)
                        o.class_score[k] += static_cast<float>(out_tensor[c * num_classes + k] - zp) * scale;
                }
                co.p_litter = pl;
                co.p_background = pb;
                const uint32_t u0 = static_cast<uint32_t>(gx * cell), v0 = static_cast<uint32_t>(gy * cell);
                co.x0 = map_coord(u0, S, img_w);
                co.y0 = map_coord(v0, S, img_h);
                co.x1 = map_coord(u0 + cell, S, img_w);
                co.y1 = map_coord(v0 + cell, S, img_h);
                co.cx = map_coord(2 * u0 + cell, 2 * S, img_w);
                co.cy = map_coord(2 * v0 + cell, 2 * S, img_h);
            }
        }
    }

    if (multi && o.n_cells > 0) {
        float total = 0.0f;
        for (int k = 1; k < num_classes; ++k) {
            total += o.class_score[k];
            if (o.best_class < 0 || o.class_score[k] > o.class_score[o.best_class]) o.best_class = k;
        }
        o.best_class_share = total > 0.0f ? o.class_score[o.best_class] / total : 0.0f;
    }

    // Connected components (8-neighbourhood) over positive cells.
    static uint8_t visited[kMaxCells];
    static int stack[kMaxCells];
    memset(visited, 0, sizeof(visited));
    for (int start = 0; start < grid * grid && o.n_regions < max_regions; ++start) {
        if (visited[start] || p_l[start] < threshold) continue;
        RegionOut& r = o.regions[o.n_regions++];
        r.gx0 = r.gy0 = 0xFF;
        r.gx1 = r.gy1 = 0;
        r.n_cells = 0;
        r.max_p = 0.0f;
        r.best_class = -1;
        r.class_share = 0.0f;
        float cls_sum[kMaxClasses] = {0.0f};
        float sum_p = 0.0f, sum_x = 0.0f, sum_y = 0.0f;
        int top = 0;
        stack[top++] = start;
        visited[start] = 1;
        while (top > 0) {
            const int c = stack[--top];
            const int gy = c / grid, gx = c % grid;
            const float p = p_l[c];
            if (gx < r.gx0) r.gx0 = static_cast<uint8_t>(gx);
            if (gy < r.gy0) r.gy0 = static_cast<uint8_t>(gy);
            if (gx > r.gx1) r.gx1 = static_cast<uint8_t>(gx);
            if (gy > r.gy1) r.gy1 = static_cast<uint8_t>(gy);
            ++r.n_cells;
            if (p > r.max_p) r.max_p = p;
            sum_p += p;
            sum_x += p * (static_cast<float>(gx) + 0.5f);
            sum_y += p * (static_cast<float>(gy) + 0.5f);
            if (multi) {
                for (int k = 1; k < num_classes; ++k)
                    cls_sum[k] += static_cast<float>(out_tensor[c * num_classes + k] - zp) * scale;
            }
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = gx + dx, ny = gy + dy;
                    if (nx < 0 || ny < 0 || nx >= grid || ny >= grid) continue;
                    const int n = ny * grid + nx;
                    if (!visited[n] && p_l[n] >= threshold) {
                        visited[n] = 1;
                        stack[top++] = n;
                    }
                }
            }
        }
        r.mean_p = sum_p / static_cast<float>(r.n_cells);
        if (multi) {
            float tot = 0.0f;
            int best = 1;
            for (int k = 1; k < num_classes; ++k) {
                tot += cls_sum[k];
                if (cls_sum[k] > cls_sum[best]) best = k;
            }
            r.best_class = static_cast<int8_t>(best);
            r.class_share = tot > 0.0f ? cls_sum[best] / tot : 0.0f;
        }
        const float px_per_cell_x = static_cast<float>(cell) * static_cast<float>(img_w) / static_cast<float>(S);
        const float px_per_cell_y = static_cast<float>(cell) * static_cast<float>(img_h) / static_cast<float>(S);
        r.centroid_x = sum_p > 0.0f ? (sum_x / sum_p) * px_per_cell_x : 0.0f;
        r.centroid_y = sum_p > 0.0f ? (sum_y / sum_p) * px_per_cell_y : 0.0f;
        r.x0 = map_coord(static_cast<uint32_t>(r.gx0 * cell), S, img_w);
        r.y0 = map_coord(static_cast<uint32_t>(r.gy0 * cell), S, img_h);
        r.x1 = map_coord(static_cast<uint32_t>((r.gx1 + 1) * cell), S, img_w);
        r.y1 = map_coord(static_cast<uint32_t>((r.gy1 + 1) * cell), S, img_h);
    }
    return true;
}

// Everything the RESULT message needs besides the FOMO output.
struct ResultMeta {
    uint16_t jpeg_width, jpeg_height;
    uint16_t decoded_width, decoded_height;
    uint8_t scale_shift;
    uint8_t flags;
    uint8_t input_size;
    uint32_t decode_us, quantize_us, inference_us, postprocess_us;
};

// Serialises a RESULT payload (docs/PROTOCOL.md §5). Returns the size, 0 if 'cap' is too small.
static inline size_t encode_result(const Output& o, const ResultMeta& m, uint8_t* buf, size_t cap) {
    proto::ByteWriter w(buf, cap);
    w.u8(1);
    w.u16(m.jpeg_width);
    w.u16(m.jpeg_height);
    w.u16(m.decoded_width);
    w.u16(m.decoded_height);
    w.u8(m.scale_shift);
    w.u8(m.flags);
    w.u8(m.input_size);
    w.u8(static_cast<uint8_t>(o.grid));
    w.u8(static_cast<uint8_t>(o.cell));
    w.f32(o.threshold);
    w.u32(m.decode_us);
    w.u32(m.quantize_us);
    w.u32(m.inference_us);
    w.u32(m.postprocess_us);
    w.f32(o.out_scale);
    w.i32(o.out_zero_point);
    w.f32(o.max_p);
    w.u16(static_cast<uint16_t>(o.n_cells));   // positive cells
    w.u16(static_cast<uint16_t>(o.n_cells));   // records that follow
    for (int i = 0; i < o.n_cells; ++i) {
        const CellOut& c = o.cells[i];
        w.u8(c.gx);
        w.u8(c.gy);
        w.i8(c.q_litter);
        w.i8(c.q_background);
        w.f32(c.p_litter);
        w.f32(c.p_background);
        w.u16(c.x0);
        w.u16(c.y0);
        w.u16(c.x1);
        w.u16(c.y1);
        w.u16(c.cx);
        w.u16(c.cy);
    }
    w.u8(static_cast<uint8_t>(o.n_regions));
    for (int i = 0; i < o.n_regions; ++i) {
        const RegionOut& r = o.regions[i];
        w.u8(r.gx0);
        w.u8(r.gy0);
        w.u8(r.gx1);
        w.u8(r.gy1);
        w.u16(r.n_cells);
        w.f32(r.max_p);
        w.f32(r.mean_p);
        w.f32(r.centroid_x);
        w.f32(r.centroid_y);
        w.u16(r.x0);
        w.u16(r.y0);
        w.u16(r.x1);
        w.u16(r.y1);
    }
    w.bytes(o.grid_q, static_cast<size_t>(o.grid) * o.grid);
    return w.overflow() ? 0 : w.size();
}

}  // namespace fomo
