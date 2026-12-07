# Coastal litter segmentation on an ESP32-S3

Team **Elada** (Med Oussema Chihi, Nacir Brahmi) · GREENATHON 1.0 · Challenge Coastal-FoundationSeg · ENSIT Tunis, December 2026

A 64 KB INT8 model that finds litter in 640×640 drone images and names its material
(Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood), running entirely on an ESP32-S3 microcontroller.
A PC app sends the image over USB and shows the result; an SH1106 OLED on the board shows the status.

![Detections from the final v3 model on real beach photos, one object per class](benchmarks/demo_materials_v3.jpg)

## Contents

- [Results](#results-1440-never-seen-test-images-int8)
- [See it without the board](#see-it-without-the-board)
- [Repository layout](#repository-layout)
- [Model](#model)
- [Reproduce](#reproduce)

## Results (1,440 never-seen test images, INT8)

| Metric | Value |
|---|---|
| mIoU | 0.730 |
| Mask mAP50 / mAP50-95 (7 classes) | 0.220 / 0.084 |
| Object precision / recall / F1 | 0.846 / 0.677 / 0.752 |
| Latency p50 / p95 on the ESP32-S3 | 725 ms / 750 ms (1.38 FPS) |
| Model | 20,952 parameters · 16.4 M MACs · 64 KB INT8 |
| INT8 vs FP32 mask mAP50-95 | 0.1149 vs 0.1139 (no loss) |

Full numbers: [`benchmarks/BENCHMARKS.md`](benchmarks/BENCHMARKS.md) and the JSON files in `benchmarks/`.

## See it without the board

No ESP32-S3 on hand?

- Open [`simulation/beach_survey.html`](simulation/beach_survey.html) directly in a browser — a self-contained, interactive walkthrough of a drone survey and the on-device pipeline, no install needed.
- The Windows app (`ESP32_Litter_Detection/pc_app`) also runs against a non-AI firmware stub compiled for PC, so you can see the interface and protocol without any hardware; see "Tests" in [`ESP32_Litter_Detection/README.md`](ESP32_Litter_Detection/README.md).

## Repository layout

The final submission is `output_esp32_v3_7cls/` (model) + `ESP32_Litter_Detection/` (firmware and PC app) + `standalone/train_fomo_v2.py` (training). Everything below that line is earlier work, kept for context.

| Folder | Content |
|---|---|
| `standalone/` | Training (`train_fomo_v2.py` — final model), evaluation (`seg_eval.py`, `benchmark_models.py`), report (`make_report.py`). Details: [`standalone/README.md`](standalone/README.md) |
| `ESP32_Litter_Detection/` | Final PlatformIO firmware (TFLite Micro + ESP-NN, JPEG decoder, OLED) and PC app (PySide6), plus tools and tests. Full setup, wiring and troubleshooting: [`ESP32_Litter_Detection/README.md`](ESP32_Litter_Detection/README.md) |
| `output_esp32_v3_7cls/` | Final model: `model_int8.tflite`, `model.keras`, firmware model files, training report |
| `benchmarks/` | Metrics, charts, presentations, reproducibility notes: [`benchmarks/BENCHMARKS.md`](benchmarks/BENCHMARKS.md), [`benchmarks/REPRODUCIBILITY.md`](benchmarks/REPRODUCIBILITY.md) |
| `Elada_submission/` | Challenge deliverables (predictions JSON, ONNX/TFLite/Keras model, report PDF): [`Elada_submission/README.md`](Elada_submission/README.md) |
| `simulation/` | `beach_survey.html` — the no-hardware interactive demo above |
| `*.ipynb` | Exploration notebooks (Colab/Kaggle) |
| — *earlier work, not part of the final submission* — | |
| `output_esp32_v2/`, `output_esp32/` | Earlier models (v2 binary, v1 baseline) |
| `training/` | Simpler local trainer (`run_local.py`) for the earlier 96×96 binary model; superseded by `standalone/train_fomo_v2.py`. Details: [`training/README.md`](training/README.md) |
| `firmware_template/` | Minimal `main.cpp` paired with `training/run_local.py`'s output; not the firmware used for the results above (that's `ESP32_Litter_Detection/`) |
| `Greenathon_Project/` | Early ESP-IDF/CMake firmware prototype, superseded by `ESP32_Litter_Detection/` |

## Model

MobileNetV2 (α 0.35, ImageNet weights) cut at stride 8 + 1×1 head → 20×20 grid × 8 classes (FOMO style).
Polygon labels are rasterised to grid cells; training uses class-balanced repeat-factor sampling,
flips, 90° rotations and colour jitter; export is full INT8 TFLite.

## Reproduce

Dataset: TUN-MED-MAR-UAV-LITTER (Roboflow, YOLO segmentation format), unpacked into `dataset/` with
`train/`, `valid/`, `test/` sub-folders (not included in this repository).

```bash
pip install tensorflow pillow scipy pycocotools matplotlib
python standalone/train_fomo_v2.py --dataset dataset --size 160 --epochs 18 --classes 7 --balance rfs --seed 0 --out output_esp32_v3_7cls
python standalone/seg_eval.py --dataset dataset --model output_esp32_v3_7cls/model_int8.tflite --keras output_esp32_v3_7cls/model.keras --name v3_7class --out benchmarks/seg_v3_7class.json
```

Firmware (from `ESP32_Litter_Detection/`, PlatformIO Core 6.2+):

```bash
pio run -e esp32s3-com -t upload --upload-port COM3
python pc_app/main.py
```

Versions and seeds: [`benchmarks/REPRODUCIBILITY.md`](benchmarks/REPRODUCIBILITY.md).
