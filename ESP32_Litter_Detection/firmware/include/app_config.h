// Application settings. Every value can be overridden by defining it before this
// header is included, or with -D on the compiler command line (PlatformIO: build_flags in
// platformio.ini, e.g. -DAPP_TENSOR_ARENA_SIZE=131072).
#pragma once

#include "model_config.h"

// ---- Firmware identity ----------------------------------------------------
#define APP_FW_MAJOR 1
#define APP_FW_MINOR 0
#define APP_FW_PATCH 0

// ---- Serial link ------------------------------------------------------------
// Used only when Serial is a UART (USB CDC On Boot = Disabled). Native USB CDC ignores it.
#ifndef APP_SERIAL_BAUD
#define APP_SERIAL_BAUD 921600
#endif
// Driver receive buffer. Must hold at least one full DATA frame (APP_MAX_CHUNK + 11).
#ifndef APP_SERIAL_RX_BUFFER
#define APP_SERIAL_RX_BUFFER 16384
#endif
// Largest DATA chunk the PC may send. The PC uses min(its setting, this value).
#ifndef APP_MAX_CHUNK
#define APP_MAX_CHUNK 4096
#endif
// No valid frame for this long while receiving an image => ERROR(TIMEOUT).
#ifndef APP_RX_TIMEOUT_MS
#define APP_RX_TIMEOUT_MS 5000
#endif
// An incomplete frame is dropped if no byte arrives for this long.
#ifndef APP_FRAME_BYTE_TIMEOUT_MS
#define APP_FRAME_BYTE_TIMEOUT_MS 500
#endif

// ---- Image limits -------------------------------------------------------------
// Checked BEFORE allocating the receive buffer (PSRAM). 8 MB PSRAM on N16R8.
#ifndef APP_MAX_JPEG_BYTES
#define APP_MAX_JPEG_BYTES (4u * 1024u * 1024u)
#endif
// Largest accepted width/height in the JPEG header.
#ifndef APP_MAX_JPEG_DIMENSION
#define APP_MAX_JPEG_DIMENSION 12000
#endif
// JPEG DCT down-scaling (1/2, 1/4, 1/8) is used only while the decoded image stays at least
// APP_JPEG_MIN_DECODED_FACTOR x the model input on both axes. 0 = always full resolution
// (closest to the training pipeline, slowest). See README "Preprocessing".
// 2 = decode 640x640 JPEGs at 1/2 scale (320x320) then exact PIL-bilinear resize to 160: 288 ms decode,
// board accuracy = PC accuracy (F1 0.709 vs 0.715). 1 = direct 1/4 decode: 123 ms but F1 drops to 0.657
// (DCT scaling != the PIL resize used in training). 4 = full decode: 462 ms. Measured on 200 test images.
#ifndef APP_JPEG_MIN_DECODED_FACTOR
#define APP_JPEG_MIN_DECODED_FACTOR 2
#endif

// ---- Detection ----------------------------------------------------------------
#ifndef APP_DEFAULT_THRESHOLD
#define APP_DEFAULT_THRESHOLD MODEL_THRESHOLD
#endif
#ifndef APP_MAX_REGIONS
#define APP_MAX_REGIONS 32
#endif

// ---- TensorFlow Lite Micro ----------------------------------------------------
// model_config.h suggests MODEL_ARENA_SIZE (512 KB). The real model needs ~50 KB (measured
// with TFLite Micro, tests/test_model.py); 160 KB leaves room for ESP-NN scratch buffers and
// fits in internal RAM (faster). If internal RAM is short, main.cpp falls back to PSRAM.
// The PC app shows the bytes actually used ("arena used").
// v2 (MobileNetV2 FOMO, 160x160): activations need ~0.5 MB, so the arena lives in PSRAM
// (main.cpp tries internal RAM first and falls back to PSRAM automatically).
#ifndef APP_TENSOR_ARENA_SIZE
#define APP_TENSOR_ARENA_SIZE (1024u * 1024u)
#endif

// ---- Cooperative scheduling ---------------------------------------------------
// Long JPEG decodes give the RTOS a tick this often so watchdogs and USB keep running.
#ifndef APP_YIELD_INTERVAL_MS
#define APP_YIELD_INTERVAL_MS 50
#endif

// ---- OLED status screen (SH1106 1.3" 128x64, I2C) --------------------------------
// Shows READY / RECEIVING / DETECTING / LITTER! / NO LITTER / ERROR. If no screen answers
// on the bus at boot, the firmware simply runs without it. APP_OLED_ENABLE 0 removes it.
#ifndef APP_OLED_ENABLE
#define APP_OLED_ENABLE 1
#endif
#ifndef APP_OLED_SDA
#define APP_OLED_SDA 8
#endif
#ifndef APP_OLED_SCL
#define APP_OLED_SCL 9
#endif
