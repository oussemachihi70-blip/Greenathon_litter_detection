#pragma once
// v2: MobileNetV2-0.35 FOMO, 160x160 input, threshold tuned on the validation split
#define MODEL_INPUT_SIZE 160
#define MODEL_GRID 20
#define MODEL_CELL 8
#define MODEL_NUM_CLASSES 8
#define MODEL_THRESHOLD 0.80f
#define MODEL_ARENA_SIZE (864 * 1024)
#define MODEL_NUM_OPS 5
#define MODEL_REGISTER_OPS(r) do { r.AddAdd(); r.AddConv2D(); r.AddDepthwiseConv2D(); r.AddMul(); r.AddSoftmax(); } while (0)
static const char* const MODEL_CLASS_NAMES[8] = {"background", "Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"};
