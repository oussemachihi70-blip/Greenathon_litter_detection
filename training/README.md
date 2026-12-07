# Local training for ESP32-S3

Use Python 3.10 or 3.11. Do not use Python 3.13: TensorFlow is not available
for the local training setup on that version.

Install dependencies in a virtual environment, from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r training\requirements.txt
```

Extract the Roboflow dataset first. Its root should contain `data.yaml` and
the usual `train`, `valid`, and `test` image/label folders. Then train:

```powershell
python training\run_local.py --dataset "D:\datasets\Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images.v1i.yolov11"
```

The default model is deliberately small:

- 96x96 RGB input
- MobileNetV2, width 0.35
- binary litter-versus-background FOMO grid detector
- full int8 quantization
- 3 MB TFLite Micro arena in the ESP32-S3's 8 MB PSRAM

It writes the trained `model_int8.tflite`, a test report, and `firmware_src/`
containing the generated C++ model weights/configuration. Copy those generated
files with `firmware_template/src/main.cpp` into your PlatformIO `src/` folder.

For better small-object recall, rerun with `--img-size 128`. For individual
waste categories instead of one `litter` class, add `--multiclass`; that model
is larger and usually less reliable with class-imbalanced data.
