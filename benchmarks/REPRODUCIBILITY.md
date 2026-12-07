# Reproducibility: ESP32-S3 litter model (GREENATHON P7)

## Software

| Component | Version |
|---|---|
| Python | 3.14.0 (Windows 10 21H2, x64) |
| TensorFlow / Keras | 2.22.0 (CPU training, Intel i7-10750H) |
| NumPy / Pillow / SciPy | 2.3.4 / 12.1.0 / 1.17.1 |
| pycocotools / matplotlib | latest pip / 3.10.8 |
| PlatformIO Core | 6.2.0 |
| ESP32 platform | pioarduino 55.03.313 = Arduino-ESP32 3.3.13 (ESP-IDF 5.5) |
| TFLite Micro | esp-tflite-micro 1.4.3 + ESP-NN 1.5.0 (bundled with the core) |
| Libraries | JPEGDEC ~1.8.4, U8g2 ^2.35.9 |

## Hardware

ESP32-S3-DevKitC-1 N16R8: Xtensa LX7 dual core 240 MHz, 512 KB SRAM, 8 MB octal PSRAM, 16 MB flash,
CH343 USB-UART (921600 baud), SH1106 1.3" I2C OLED on GPIO 8 (SDA) / 9 (SCL).

## Data

TUN-MED-MAR-UAV-LITTER (Roboflow v1, YOLO segmentation polygons, 640x640): train 7,624 / valid 475 /
test 1,440 images. The test split is never used for training, early stopping or threshold selection.

## Commands (from the `greenathon` folder)

```
# v2 binary (litter vs background), seed 0
python standalone/train_fomo_v2.py --dataset dataset --size 160 --epochs 35 --balance none --seed 0 --out output_esp32_v2
# v3: 7 classes, class-balanced repeat-factor sampling, seed 0 (final embedded model)
python standalone/train_fomo_v2.py --dataset dataset --size 160 --epochs 18 --classes 7 --balance rfs --seed 0 --out output_esp32_v3_7cls

# PC metrics (object P/R/F1), segmentation metrics (mask mAP, mIoU, COCO predictions), report
python standalone/benchmark_models.py --dataset dataset --model "v3 7-class balanced (160px)=output_esp32_v3_7cls/model_int8.tflite" --out benchmarks/pc_metrics_v3.json
python standalone/seg_eval.py --dataset dataset --model output_esp32_v3_7cls/model_int8.tflite --keras output_esp32_v3_7cls/model.keras --name v3_7class --team Team --out benchmarks/seg_v3_7class.json
python standalone/make_report.py --bench benchmarks --dataset dataset

# Firmware (ESP32_Litter_Detection folder; short PlatformIO path because of Windows path limits)
$env:PLATFORMIO_CORE_DIR = 'C:\pio'
pio run -e esp32s3-com -t upload --upload-port COM3
# On-board benchmark (jury metrics); add --watts <USB meter reading> for energy
python tools/benchmark_device.py --port COM3 --dataset ../dataset --n 200 --out ../benchmarks/device_v3.json
```

## Seeds

All runs use `tf.keras.utils.set_random_seed(seed)` and a NumPy generator seeded with the same value for the
class-balanced sampling. Reported runs: seed 0. The 3-5 seed study required by the challenge was not run
in the available time (one 160 px run = 28-48 min on CPU); the command above with `--seed 1..4` reproduces it.
