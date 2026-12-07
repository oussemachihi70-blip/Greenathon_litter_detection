// ESP32 AI Litter Detection - firmware for ESP32-S3 N16R8 (16 MB flash, 8 MB octal PSRAM)
//
// Receives a JPEG from the PC over USB serial, decodes it, resizes it exactly like the
// training pipeline (PIL BILINEAR), runs the INT8 FOMO model with TensorFlow Lite Micro and
// sends the litter grid back. ALL neural-network inference runs here, on the ESP32-S3.
//
// PlatformIO: board, PSRAM, flash, USB mode and libraries are all set in platformio.ini
// (project root). Choose env "esp32s3-com" or "esp32s3-usb" to match the USB-C socket used.
// Libraries: JPEGDEC (Larry Bank, lib_deps). TensorFlow Lite Micro is part of the ESP32 core 3.x.
// Full settings and the serial protocol: README.md and docs/PROTOCOL.md.
//
// Do not print text on Serial: the port carries the binary protocol (use log() frames).

#include <Arduino.h>

#include "esp_heap_caps.h"
#include "esp_timer.h"

#include "app_config.h"
#if APP_OLED_ENABLE
#include <U8g2lib.h>
#include <Wire.h>
#endif

#include "app_config.h"
#include "device_app.h"
#include "model_data.h"

// Arduino loop task stack (default 8 KB): v2 post-processing and the TFLM interpreter need more.
SET_LOOP_TASK_STACK_SIZE(16 * 1024);

// ------------------------------------------------------------------- OLED status screen
#if APP_OLED_ENABLE
static U8G2_SH1106_128X64_NONAME_F_HW_I2C g_oled(U8G2_R0, U8X8_PIN_NONE);
static bool g_oled_ok = false;
static char g_oled_info[64];

static void oled_begin() {
    Wire.begin(APP_OLED_SDA, APP_OLED_SCL, 400000);
    uint8_t addr = 0;
    for (uint8_t a : {0x3C, 0x3D}) {
        Wire.beginTransmission(a);
        if (Wire.endTransmission() == 0) { addr = a; break; }
    }
    if (!addr) {
        snprintf(g_oled_info, sizeof(g_oled_info), "OLED: no screen found (SDA %d, SCL %d)", APP_OLED_SDA,
                 APP_OLED_SCL);
        return;
    }
    g_oled.setI2CAddress(addr << 1);
    g_oled.setBusClock(400000);
    g_oled_ok = g_oled.begin();
    snprintf(g_oled_info, sizeof(g_oled_info), "OLED: SH1106 at 0x%02X (SDA %d, SCL %d)%s", addr, APP_OLED_SDA,
             APP_OLED_SCL, g_oled_ok ? "" : " init failed");
}

static void oled_center(const char* s, int y) {
    const int w = g_oled.getStrWidth(s);
    g_oled.drawStr(w < 128 ? (128 - w) / 2 : 0, y, s);
}

static void oled_show(Hal::Status st, int cells, float max_p, const char* text) {
    if (!g_oled_ok) return;
    static const char* const kTitle[] = {"READY", "RECEIVING", "DETECTING", "LITTER!", "NO LITTER", "ERROR"};
    char line[40] = "";
    switch (st) {
        case Hal::ST_READY: snprintf(line, sizeof(line), "%s", text ? text : ""); break;
        case Hal::ST_RECEIVING: snprintf(line, sizeof(line), "image from PC..."); break;
        case Hal::ST_DETECTING: snprintf(line, sizeof(line), "running the model..."); break;
        case Hal::ST_LITTER:
            if (text) snprintf(line, sizeof(line), "%s  p %.2f", text, max_p);
            else snprintf(line, sizeof(line), "cells %d  max p %.2f", cells, max_p);
            break;
        case Hal::ST_NO_LITTER: snprintf(line, sizeof(line), "cells %d  max p %.2f", cells, max_p); break;
        case Hal::ST_ERROR: snprintf(line, sizeof(line), "%.21s", text ? text : ""); break;
    }
    g_oled.clearBuffer();
    g_oled.setFont(u8g2_font_6x10_tf);
    oled_center("Litter AI - ESP32", 9);
    g_oled.drawHLine(0, 12, 128);
    if (st == Hal::ST_LITTER) {             // inverted banner: visible from a distance
        g_oled.drawBox(0, 18, 128, 24);
        g_oled.setDrawColor(0);
    }
    g_oled.setFont(u8g2_font_helvB14_tf);
    oled_center(kTitle[st], 37);
    g_oled.setDrawColor(1);
    g_oled.setFont(u8g2_font_6x10_tf);
    oled_center(line, 58);
    g_oled.sendBuffer();
}
#endif

// ----------------------------------------------------------------------------- HAL
class ArduinoHal : public Hal {
public:
    size_t read(uint8_t* buf, size_t max) override {
        const int avail = Serial.available();
        if (avail <= 0) return 0;
        const size_t n = static_cast<size_t>(avail) < max ? static_cast<size_t>(avail) : max;
        return Serial.read(buf, n);
    }

    void write(const uint8_t* data, size_t len) override { Serial.write(data, len); }

    uint32_t millis() override { return ::millis(); }
    uint32_t micros() override { return static_cast<uint32_t>(esp_timer_get_time()); }

    // Large temporary buffers (JPEG, resize tables) go to PSRAM; internal RAM as fallback.
    void* alloc_large(size_t bytes) override {
        void* p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!p) p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        return p;
    }
    void release(void* p) override {
        if (p) heap_caps_free(p);
    }

    // vTaskDelay(1) lets the idle task and USB stack run during long decodes.
    void yield() override { vTaskDelay(1); }

    void memory_stats(uint32_t& psram_total, uint32_t& psram_free, uint32_t& heap_free) override {
        psram_total = static_cast<uint32_t>(ESP.getPsramSize());
        psram_free = static_cast<uint32_t>(ESP.getFreePsram());
        heap_free = static_cast<uint32_t>(ESP.getFreeHeap());
    }

#if APP_OLED_ENABLE
    void show_status(Status st, int cells, float max_p, const char* text) override {
        oled_show(st, cells, max_p, text);
    }
    const char* display_info() override { return g_oled_info; }
#endif
    float temperature_c() override { return temperatureRead(); }   // ESP32-S3 internal sensor
};

static ArduinoHal g_hal;
static InferenceEngine g_engine;
static DeviceApp g_app(g_hal, g_engine);

// Tensor arena: internal RAM is faster; PSRAM is used if the configured size does not fit.
static uint8_t* allocate_arena(size_t size, const char** where) {
    uint8_t* p = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    *where = "internal RAM";
    if (!p) {
        p = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        *where = "PSRAM";
    }
    return p;
}

void setup() {
    // The receive buffer must be set before begin() for a UART Serial.
    Serial.setRxBufferSize(APP_SERIAL_RX_BUFFER);
    Serial.begin(APP_SERIAL_BAUD);
    // Give a native-USB host a moment to open the port (never blocks for long).
    const uint32_t t0 = millis();
    while (!Serial && millis() - t0 < 1500) delay(10);

#if APP_OLED_ENABLE
    oled_begin();
#endif

    const char* where = "";
    uint8_t* arena = allocate_arena(APP_TENSOR_ARENA_SIZE, &where);
    g_engine.begin(g_model, arena, APP_TENSOR_ARENA_SIZE, where);
    g_app.begin();   // sends READY (with the init status) to the PC
}

void loop() {
    g_app.poll();
    // Nothing else to do: yield so lower-priority tasks (USB, idle) can run.
    delay(1);
}
