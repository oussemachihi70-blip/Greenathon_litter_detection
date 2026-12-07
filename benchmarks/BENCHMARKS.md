# Benchmarks: ESP32-S3 litter detector (v1 / v2 / v3)

Test set: **1440 drone images, 3291 litter objects** (Tunisian Mediterranean coastal litter dataset, test split). Threshold chosen on the validation split (475 images), then fixed for the test set.

## Accuracy (object level, int8 model)

| Model | Input | Threshold | Precision | Recall | F1 | Cell F1 | Model size |
|---|---|---|---|---|---|---|---|
| v1 older (96px) | 96x96 | 0.55 | 0.638 | 0.520 | **0.573** | 0.309 | 12.3 KiB |
| v1 current (96px) | 96x96 | 0.45 | 0.553 | 0.456 | **0.500** | 0.412 | 12.0 KiB |
| v2 binary (160px) | 160x160 | 0.75 | 0.817 | 0.679 | **0.741** | 0.651 | 63.2 KiB |
| v3 7-class balanced (160px) | 160x160 | 0.80 | 0.846 | 0.677 | **0.752** | 0.672 | 63.5 KiB |

TP/FP/FN at the chosen threshold:

- v1 older (96px): 1711 found, 969 false alarms, 1580 missed
- v1 current (96px): 1500 found, 1214 false alarms, 1791 missed
- v2 binary (160px): 2234 found, 502 false alarms, 1057 missed
- v3 7-class balanced (160px): 2227 found, 405 false alarms, 1064 missed

## On the ESP32-S3 (measured on the board)

| Model | Images | Inference (NN) | JPEG decode+resize | ESP32 total | PC round trip (USB) | Arena | Object F1 from board outputs |
|---|---|---|---|---|---|---|---|
| v1 current (96px) | 200 | 16.3 ms | 462 ms | 520 ms | 1.68 s | 61 KiB | 0.465 (P 0.53 / R 0.41) |
| v2 binary (160px) | 200 | 383.9 ms | 124 ms | 558 ms | 1.72 s | 425 KiB | 0.671 (P 0.84 / R 0.56) |
| v3 7-class balanced (160px) | 200 | 385.1 ms | 288 ms | 725 ms | 1.89 s | 425 KiB | 0.709 (P 0.82 / R 0.62) |

Medians over the first images of the test split. *ESP32 total* = validation + decode + resize + quantization + inference + post-processing on the chip; the round trip adds the USB serial transfer of the JPEG (921600 baud).

## Metric definition

FOMO outputs a grid of litter probabilities (one cell = 8x8 input pixels). Cells above the threshold are grouped into 8-connected regions; a region counts as a correct detection (TP) when its centroid falls inside a ground-truth object box (enlarged by half a cell) that is not already matched. Unmatched regions are false positives, unmatched objects are misses. *Cell F1* compares positive cells with the cells covered by the labelled polygons.

## Final model training (v3)

- MobileNetV2 (alpha 0.35, ImageNet weights) cut at stride 8 + 1x1 head, 20,952 parameters
- input 160x160, 18 epochs, CPU training 28 min, full-int8 export (64 KiB)
- polygon labels rasterised to grid cells; flips, 90 deg rotations, brightness/contrast/saturation
- operators: ADD, CONV_2D, DEPTHWISE_CONV_2D, MUL, SOFTMAX

## Charts

![accuracy](chart_accuracy.png)

![pr](chart_pr_curve.png)

![latency](chart_esp32_latency.png)

![training](chart_training.png)

Examples (yellow = ground truth, red = cells detected as litter):

![examples](examples_v1_vs_v2.jpg)


# GREENATHON Coastal-FoundationSeg metrics (embedded model)

## Ablation (test set, int8, measured contribution of each change)

| Step | Change | Object F1 | mask mAP50-95 | mask mAP50 | mIoU |
|---|---|---|---|---|---|
| v1 current (96px) | v1 (team baseline): 4-layer CNN 96 px, labels = first polygon vertex | 0.500 | 0.010 | 0.040 | 0.606 |
| v2 binary (160px) | + correct polygon labels, MobileNetV2-0.35 ImageNet (FOMO), 160 px, augmentation | 0.741 (+0.242) | 0.122 (+0.111) | 0.314 (+0.275) | 0.721 (+0.115) |
| v3 7-class balanced (160px) | + 7 classes + class-balanced sampling (P1) | 0.752 (+0.011) | 0.115 (-0.007) | 0.315 (+0.001) | 0.730 (+0.010) |

Class-agnostic metrics (all litter merged) so the three models are comparable; v3's 7-class mask mAP is in the P4 table below.

## P4: segmentation on the test set (masks from the FOMO grid)

| Model | mask mAP50-95 (litter) | mask mAP50 | mIoU | litter IoU | mask mAP50-95 (7 classes) | mAP50 (7 classes) |
|---|---|---|---|---|---|---|
| v1_current | 0.0103 | 0.0397 | 0.6059 | 0.2804 | n/a (binary) | n/a |
| v2_binary | 0.1216 | 0.3143 | 0.7205 | 0.4783 | n/a (binary) | n/a |
| v3_7class | 0.1149 | 0.3152 | 0.7302 | 0.4951 | 0.0840 | 0.2203 |

Per-class mask AP (v3_7class):

| Class | AP50-95 | AP50 |
|---|---|---|
| Cardboard | 0.0558 | 0.1450 |
| Fabrics | 0.0188 | 0.0651 |
| Glass | 0.1320 | 0.4419 |
| Metal | 0.2757 | 0.5507 |
| Other | 0.0119 | 0.0373 |
| Plastic | 0.0810 | 0.2536 |
| Wood | 0.0126 | 0.0483 |

Masks: litter-probability grid (cell = 8x8 model pixels) upsampled bilinearly to 640x640, thresholded (threshold chosen on the validation split by mask mAP), connected components = instances. COCO evaluation with pycocotools (iouType=segm). The masks are coarse by design (20x20 grid on a microcontroller), which caps the IoU-based mAP; mIoU = mean of litter and background IoU.

## P5: quantization loss and complexity

| Model | Params | MACs | FP32 mask mAP50-95 | INT8 mask mAP50-95 | INT8 loss | INT8 model size |
|---|---|---|---|---|---|---|
| v1_current | 2,122 | 0.8 M | 0.0101 | 0.0103 | +0.0002 | 12.0 KiB |
| v2_binary | 20,754 | 16.3 M | 0.1305 | 0.1216 | -0.0089 | 63.2 KiB |
| v3_7class | 20,952 | 16.4 M | 0.1139 | 0.1149 | +0.0010 | 63.5 KiB |

## P5: measured on the ESP32-S3 (microcontroller category)

| Metric | v1 current (96px) | v2 binary (160px) | v3 7-class balanced (160px) |
|---|---|---|---|
| Board | n/a | ESP32-S3-DevKitC-1 N16R8 (Xtensa LX7 dual-core 240 MHz, 512 KB SRAM, 8 MB PSRAM, 16 MB flash) | ESP32-S3-DevKitC-1 N16R8 (Xtensa LX7 dual-core 240 MHz, 512 KB SRAM, 8 MB PSRAM, 16 MB flash) |
| Model format | n/a | TFLite INT8 (TensorFlow Lite Micro + ESP-NN) | TFLite INT8 (TensorFlow Lite Micro + ESP-NN) |
| Input | n/a | 640x640 JPEG (dataset resolution), resized on the board to the model input | 640x640 JPEG (dataset resolution), resized on the board to the model input |
| Latency p50 (ms) | n/a | 558 | 725 |
| Latency p95 (ms) | n/a | 574 | 750 |
| FPS on the board | n/a | 1.79 | 1.38 |
| FPS end-to-end incl. USB transfer | n/a | 0.57 | 0.52 |
| NN inference p50 (ms) | n/a | 383.86 | 385.14 |
| Model size (bytes) | n/a | 64712 | 65072 |
| Tensor arena used (bytes) | n/a | 435020 | 435052 |
| PSRAM used (bytes) | n/a | 1146480 | 1146480.00 |
| Internal heap free (bytes) | n/a | 254440.00 | 254368.00 |
| Chip temp start (C) | n/a | 27.80 | 28.80 |
| Chip temp end (C) | n/a | 29.80 | 29.80 |
| Throttling | n/a | none (ESP32-S3 has no thermal throttling; clock fixed at 240 MHz) | none (ESP32-S3 has no thermal throttling; clock fixed at 240 MHz) |
| Power (W, USB meter) | to measure (USB wattmeter) | to measure (USB wattmeter) | to measure (USB wattmeter) |
| Energy (J/image) | to measure (USB wattmeter) | to measure (USB wattmeter) | to measure (USB wattmeter) |
| FPS/W | to measure (USB wattmeter) | to measure (USB wattmeter) | to measure (USB wattmeter) |

JPEG decode trade-off (v3, same 200 test images): direct 1/4-scale DCT decode = 559 ms p50 but object F1 0.657 on the board (PC 0.715); 1/2-scale decode + exact bilinear resize (kept) = F1 0.709, i.e. the board matches the PC. Both are in the same FPS/latency scoring bands, so the accurate pipeline was kept.

Scoring grid (microcontroller): FPS >=5 / 2-5 / 0.5-2 / <0.5; p95 <300 / 300-1000 / >1000 ms. Latency = everything on the chip for one 640x640 JPEG (validation, 1/4-scale JPEG decode, quantization, inference, post-processing). Energy: run tools/benchmark_device.py with --watts <USB meter reading>.

## P1: dataset balancing

| Class | Instances before | Instances per epoch after | Repeat factor |
|---|---|---|---|
| Cardboard | 1153 | 1674 | 4.57 |
| Fabrics | 2014 | 3342 | 5.04 |
| Glass | 1607 | 1971 | 3.55 |
| Metal | 1080 | 1560 | 4.66 |
| Other | 1648 | 2854 | 5.58 |
| Plastic | 8018 | 7970 | 1.00 |
| Wood | 842 | 1663 | 6.66 |

Most/least frequent class ratio: 9.5x before, 5.1x after. Method: repeat-factor sampling (inverse image frequency, capped at 8x): each epoch draws as many images as the train split, with probability proportional to the largest repeat factor of the classes it contains. Validation and test splits are untouched (never-seen images).

![balance](chart_class_balance.png)
