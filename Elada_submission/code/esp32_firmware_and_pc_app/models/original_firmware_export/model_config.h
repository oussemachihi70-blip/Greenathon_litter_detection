#pragma once
#define MODEL_INPUT_SIZE 96
#define MODEL_GRID 12
#define MODEL_CELL 8
#define MODEL_NUM_CLASSES 2
#define MODEL_THRESHOLD 0.50f
#define MODEL_ARENA_SIZE (512 * 1024)
#define MODEL_NUM_OPS 8
#define MODEL_REGISTER_OPS(r) do { r.AddConv2D(); r.AddDepthwiseConv2D(); r.AddSoftmax(); r.AddMul(); r.AddQuantize(); r.AddDequantize(); r.AddReshape(); r.AddAdd(); } while (0)
static const char* const MODEL_CLASS_NAMES[2] = {"background", "litter"};
