// ESP32-S3 N16R8 - int8 FOMO litter detector
//
// Copy this file plus the generated files from Kaggle's firmware_src.zip into
// your PlatformIO project's src/ directory, then build and flash.
// The notebook generates: model_data.{h,cpp}, model_config.h and
// demo_images.{h,cpp}.  Do not substitute a model trained with different
// input/output shapes without regenerating model_config.h.

#include <Arduino.h>
#include <math.h>

#include "model_config.h"
#include "model_data.h"
#include "demo_images.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
uint8_t* tensor_arena = nullptr;

// A connected component represents one detected object, not one grid cell.
struct Blob {
  uint8_t cls;
  uint16_t cells;
  float x;
  float y;
  float score;
};

// Converts RGB bytes (0..255) into the quantized format required by the
// exported model. src must contain MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3.
bool setInputFromRgb(const uint8_t* src) {
  if (!input || input->type != kTfLiteInt8) {
    Serial.println("ERROR: expected an int8 input tensor");
    return false;
  }
  const float scale = input->params.scale;
  const int zero_point = input->params.zero_point;
  const size_t count = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3;
  for (size_t i = 0; i < count; ++i) {
    int q = static_cast<int>(lroundf(static_cast<float>(src[i]) / scale)) + zero_point;
    input->data.int8[i] = static_cast<int8_t>(constrain(q, -128, 127));
  }
  return true;
}

void printBlobs() {
  if (!output || output->type != kTfLiteInt8) {
    Serial.println("ERROR: expected an int8 output tensor");
    return;
  }

  constexpr int G = MODEL_GRID;
  constexpr int C = MODEL_NUM_CLASSES;
  uint8_t labels[G * G] = {};
  float confidence[G * G] = {};
  bool seen[G * G] = {};
  const float out_scale = output->params.scale;
  const int out_zp = output->params.zero_point;

  // Class 0 is background. Pick the highest foreground probability per cell.
  for (int y = 0; y < G; ++y) {
    for (int x = 0; x < G; ++x) {
      const int pixel = y * G + x;
      int best_class = 0;
      float best_score = 0.0f;
      for (int c = 1; c < C; ++c) {
        const int flat = pixel * C + c; // output is [1, G, G, C]
        const float p = (static_cast<int>(output->data.int8[flat]) - out_zp) * out_scale;
        if (p > best_score) {
          best_score = p;
          best_class = c;
        }
      }
      if (best_score >= MODEL_THRESHOLD) {
        labels[pixel] = static_cast<uint8_t>(best_class);
        confidence[pixel] = best_score;
      }
    }
  }

  int detections = 0;
  for (int start = 0; start < G * G; ++start) {
    if (labels[start] == 0 || seen[start]) continue;

    const uint8_t cls = labels[start];
    int stack[G * G];
    int top = 0;
    stack[top++] = start;
    seen[start] = true;
    int sum_x = 0, sum_y = 0, cells = 0;
    float score = 0.0f;

    // 4-connected, same-class grouping. This matches the notebook evaluator.
    while (top) {
      const int p = stack[--top];
      const int y = p / G;
      const int x = p % G;
      sum_x += x;
      sum_y += y;
      ++cells;
      score = max(score, confidence[p]);
      const int neighbors[4] = {p - G, p + G, p - 1, p + 1};
      for (int k = 0; k < 4; ++k) {
        const int n = neighbors[k];
        const bool horizontal_wrap = (k == 2 && x == 0) || (k == 3 && x == G - 1);
        if (n >= 0 && n < G * G && !horizontal_wrap && !seen[n] && labels[n] == cls) {
          seen[n] = true;
          stack[top++] = n;
        }
      }
    }

    ++detections;
    const float px = (sum_x / static_cast<float>(cells) + 0.5f) * MODEL_CELL;
    const float py = (sum_y / static_cast<float>(cells) + 0.5f) * MODEL_CELL;
    Serial.printf("  #%d  %s  %.0f%%  at (%.0f, %.0f), %d cell(s)\n",
                  detections, MODEL_CLASS_NAMES[cls], score * 100.0f, px, py, cells);
  }
  Serial.printf("Detected objects: %d\n", detections);
}

bool initializeModel() {
  if (!psramFound()) {
    Serial.println("ERROR: PSRAM is unavailable. Select an ESP32-S3 N16R8 board with PSRAM enabled.");
    return false;
  }
  tensor_arena = static_cast<uint8_t*>(ps_malloc(MODEL_ARENA_SIZE));
  if (!tensor_arena) {
    Serial.printf("ERROR: could not allocate %d bytes in PSRAM\n", MODEL_ARENA_SIZE);
    return false;
  }

  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("ERROR: model schema %d, runtime schema %d\n", model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  static tflite::MicroMutableOpResolver<MODEL_NUM_OPS> resolver;
  MODEL_REGISTER_OPS(resolver);
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, MODEL_ARENA_SIZE);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed; increase --arena-kb during training.");
    return false;
  }
  input = interpreter->input(0);
  output = interpreter->output(0);
  Serial.printf("Model ready: %ux%u RGB, grid %ux%u, arena %u KB\n",
                MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, MODEL_GRID, MODEL_GRID, MODEL_ARENA_SIZE / 1024);
  return true;
}

void runRgbImage(const uint8_t* rgb, const char* name) {
  Serial.printf("\n--- Inference: %s ---\n", name);
  if (!setInputFromRgb(rgb)) return;
  const uint32_t t0 = millis();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("ERROR: Invoke failed");
    return;
  }
  Serial.printf("Inference time: %lu ms\n", millis() - t0);
  printBlobs();
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\nESP32-S3 marine-litter detector");
  if (!initializeModel()) while (true) delay(1000);

  // Validates the deployed model without needing a camera. These images are
  // generated from the held-out test set by the Kaggle notebook.
  for (int i = 0; i < DEMO_COUNT; ++i) {
    runRgbImage(DEMO_IMAGES[i], "held-out test tile");
    delay(500);
  }
}

void loop() {
  // Camera integration goes here. Capture an RGB888 frame, resize it to
  // MODEL_INPUT_SIZE square, then call runRgbImage(resized_rgb, "camera").
  delay(1000);
}
