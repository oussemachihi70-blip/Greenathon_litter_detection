# Tiny local ESP32-S3 trainer

This is standalone code: it does not use the notebook. It reads normal YOLO
labels, trains one small binary `litter` detector, then exports a full-int8
TFLite file and C++ model files for TensorFlow Lite Micro.

Use Python 3.11. Run:

```bash
pip install -r standalone/requirements.txt
python standalone/train_esp32_litter.py --dataset /path/to/Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images.v1i.yolov11 --out output_esp32
```

The generated files are `output_esp32/model_int8.tflite` and
`output_esp32/firmware/model_data.cpp`, `model_data.h`, `model_config.h`.
Copy the three firmware files into your ESP32 PlatformIO `src/` folder.

The code is intentionally binary and 96x96 by default for the smallest model.
Run again with `--size 128` if it misses small objects.
