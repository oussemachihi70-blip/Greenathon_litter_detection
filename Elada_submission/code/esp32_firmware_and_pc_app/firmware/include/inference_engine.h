// TensorFlow Lite Micro wrapper.
//
// ESP32 build: uses the esp-tflite-micro library that ships precompiled inside the Espressif
// Arduino core 3.x (with ESP-NN kernels for the ESP32-S3), so no extra Arduino library is
// needed. Operators come from MODEL_REGISTER_OPS in model_config.h; tools/inspect_model.py
// checks that they cover every operator of model_int8.tflite (CONV_2D, DEPTHWISE_CONV_2D,
// SOFTMAX for this model).
//
// PC test build: tests/host/host_inference_stub.h provides the same interface WITHOUT any
// neural network (it only exercises the protocol and data flow).
#pragma once

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "model_config.h"

#if defined(ARDUINO)
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
// tflite::GetModel(): esp-tflite-micro >= 1.4 (core 3.3.x) moved the schema header to
// tensorflow/lite/micro/schema/; older releases keep it in tensorflow/lite/schema/.
#if __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

class InferenceEngine {
public:
    // 'arena' must be 16-byte aligned and stay allocated for the program lifetime.
    bool begin(const unsigned char* model_data, uint8_t* arena, size_t arena_size, const char* arena_location) {
        arena_size_ = arena_size;
        arena_location_ = arena_location;
        if (!arena) return fail("tensor arena allocation failed (%u bytes)", static_cast<unsigned>(arena_size));
        model_ = tflite::GetModel(model_data);
        if (model_->version() != TFLITE_SCHEMA_VERSION)
            return fail("model schema v%u, TFLM expects v%d", static_cast<unsigned>(model_->version()),
                        TFLITE_SCHEMA_VERSION);

        static tflite::MicroMutableOpResolver<MODEL_NUM_OPS> resolver;
        MODEL_REGISTER_OPS(resolver);
        // Constructed once (begin() is called once from setup()).
        static tflite::MicroInterpreter interpreter(model_, resolver, arena, arena_size);
        interp_ = &interpreter;
        if (interp_->AllocateTensors() != kTfLiteOk)
            return fail("AllocateTensors() failed: arena too small or operator not registered");
        if (interp_->inputs_size() != 1 || interp_->outputs_size() != 1)
            return fail("model must have exactly 1 input and 1 output");

        in_ = interp_->input(0);
        out_ = interp_->output(0);
        if (in_->type != kTfLiteInt8 || in_->dims->size != 4 || in_->dims->data[0] != 1 ||
            in_->dims->data[1] != MODEL_INPUT_SIZE || in_->dims->data[2] != MODEL_INPUT_SIZE ||
            in_->dims->data[3] != 3)
            return fail("input tensor is not int8 [1,%d,%d,3]", MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
        if (out_->type != kTfLiteInt8 || out_->dims->size != 4 || out_->dims->data[0] != 1 ||
            out_->dims->data[1] != MODEL_GRID || out_->dims->data[2] != MODEL_GRID ||
            out_->dims->data[3] != MODEL_NUM_CLASSES)
            return fail("output tensor is not int8 [1,%d,%d,%d]", MODEL_GRID, MODEL_GRID, MODEL_NUM_CLASSES);
        if (!(in_->params.scale > 0.0f) || !(out_->params.scale > 0.0f))
            return fail("missing quantization parameters on input/output");

        input_size_ = MODEL_INPUT_SIZE;
        grid_ = MODEL_GRID;
        classes_ = MODEL_NUM_CLASSES;
        cell_ = MODEL_CELL;
        in_scale_ = in_->params.scale;
        in_zp_ = in_->params.zero_point;
        out_scale_ = out_->params.scale;
        out_zp_ = out_->params.zero_point;
        arena_used_ = interp_->arena_used_bytes();
        ok_ = true;
        snprintf(status_, sizeof(status_), "OK (TFLite Micro, arena %u/%u B in %s)",
                 static_cast<unsigned>(arena_used_), static_cast<unsigned>(arena_size_), arena_location_);
        return true;
    }

    bool invoke() { return ok_ && interp_->Invoke() == kTfLiteOk; }
    int8_t* input_data() { return in_ ? in_->data.int8 : nullptr; }
    const int8_t* output_data() const { return out_ ? out_->data.int8 : nullptr; }

    bool ok() const { return ok_; }
    bool is_stub() const { return false; }
    const char* status() const { return status_; }
    int input_size() const { return input_size_; }
    int grid() const { return grid_; }
    int classes() const { return classes_; }
    int cell() const { return cell_; }
    float in_scale() const { return in_scale_; }
    int32_t in_zero_point() const { return in_zp_; }
    float out_scale() const { return out_scale_; }
    int32_t out_zero_point() const { return out_zp_; }
    size_t arena_size() const { return arena_size_; }
    size_t arena_used() const { return arena_used_; }

private:
    __attribute__((format(printf, 2, 3))) bool fail(const char* fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(status_, sizeof(status_), fmt, ap);
        va_end(ap);
        ok_ = false;
        return false;
    }

    const tflite::Model* model_ = nullptr;
    tflite::MicroInterpreter* interp_ = nullptr;
    TfLiteTensor* in_ = nullptr;
    TfLiteTensor* out_ = nullptr;
    bool ok_ = false;
    char status_[112] = "not initialised";
    const char* arena_location_ = "";
    int input_size_ = 0, grid_ = 0, classes_ = 0, cell_ = 0;
    float in_scale_ = 0.0f, out_scale_ = 0.0f;
    int32_t in_zp_ = 0, out_zp_ = 0;
    size_t arena_size_ = 0, arena_used_ = 0;
};

#else
#include "host_inference_stub.h"   // tests/host (no neural network)
#endif
