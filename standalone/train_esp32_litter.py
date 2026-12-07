"""Train/export a tiny full-int8 FOMO detector from a standard YOLO dataset.

Example:
python standalone/train_esp32_litter.py --dataset /path/to/dataset --out output_esp32
The dataset must contain train/images, train/labels, valid/images, valid/labels.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf


def images(root: Path, splits: tuple[str, ...]) -> list[Path]:
    for split in splits:
        folder = root / split / "images"
        if folder.is_dir():
            return sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return []


def yolo_label(image: Path) -> Path:
    return Path(str(image).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")).with_suffix(".txt")


def target(image: Path, grid: int) -> np.ndarray:
    # Tensor shape is grid x grid x [background, litter].
    result = np.zeros((grid, grid, 2), dtype=np.float32)
    result[..., 0] = 1.0
    label = yolo_label(image)
    if not label.exists():
        return result
    for line in label.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        try:
            x, y = float(fields[1]), float(fields[2])
        except ValueError:
            continue
        gx = min(grid - 1, max(0, int(x * grid)))
        gy = min(grid - 1, max(0, int(y * grid)))
        result[gy, gx] = (0.0, 1.0)  # all original categories -> litter
    return result


def make_dataset(files: list[Path], size: int, training: bool) -> tf.data.Dataset:
    grid = size // 8

    def generator():
        items = files.copy()
        if training:
            random.shuffle(items)
        for path in items:
            with Image.open(path) as photo:
                x = np.asarray(photo.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
            if training:
                x = np.clip(x * random.uniform(0.80, 1.20), 0, 255)
            yield x, target(path, grid)

    sig = (tf.TensorSpec((size, size, 3), tf.float32), tf.TensorSpec((grid, grid, 2), tf.float32))
    return tf.data.Dataset.from_generator(generator, output_signature=sig).batch(32).prefetch(tf.data.AUTOTUNE)


def make_model(size: int) -> tf.keras.Model:
    # Only three downsampling stages => output grid is input/8, like FOMO.
    inp = tf.keras.Input((size, size, 3), name="image")
    x = tf.keras.layers.Rescaling(1 / 255.0)(inp)
    x = tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(16, 1, activation="relu")(x)
    x = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(24, 1, activation="relu")(x)
    x = tf.keras.layers.DepthwiseConv2D(3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(32, 1, activation="relu")(x)
    x = tf.keras.layers.Conv2D(2, 1)(x)
    return tf.keras.Model(inp, tf.keras.layers.Softmax(name="probabilities")(x), name="tiny_litter_fomo")


def loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    # Waste is rare: foreground cells count 12 times more than background cells.
    cross_entropy = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    weight = 1.0 + 11.0 * y_true[..., 1]
    return tf.reduce_mean(cross_entropy * weight)


def save_firmware(model_bytes: bytes, directory: Path, size: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    items = [f"0x{b:02x}" for b in model_bytes]
    wrapped = "\n".join(", ".join(items[i:i + 16]) + "," for i in range(0, len(items), 16))
    (directory / "model_data.h").write_text("#pragma once\nextern const unsigned char g_model[];\nextern const unsigned int g_model_len;\n", encoding="utf-8")
    (directory / "model_data.cpp").write_text(
        '#include "model_data.h"\n'
        f"alignas(16) const unsigned char g_model[] = {{\n{wrapped}\n}};\nconst unsigned int g_model_len = {len(model_bytes)};\n",
        encoding="utf-8")
    (directory / "model_config.h").write_text(
        "#pragma once\n"
        f"#define MODEL_INPUT_SIZE {size}\n#define MODEL_GRID {size // 8}\n#define MODEL_CELL 8\n"
        "#define MODEL_NUM_CLASSES 2\n#define MODEL_THRESHOLD 0.50f\n#define MODEL_ARENA_SIZE (512 * 1024)\n"
        "#define MODEL_NUM_OPS 8\n"
        "#define MODEL_REGISTER_OPS(r) do { r.AddConv2D(); r.AddDepthwiseConv2D(); r.AddSoftmax(); r.AddMul(); r.AddQuantize(); r.AddDequantize(); r.AddReshape(); r.AddAdd(); } while (0)\n"
        'static const char* const MODEL_CLASS_NAMES[2] = {"background", "litter"};\n', encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--out", default="output_esp32", type=Path)
    ap.add_argument("--size", choices=(96, 128), default=96, type=int)
    ap.add_argument("--epochs", default=70, type=int)
    args = ap.parse_args()
    root = args.dataset.resolve()
    train, valid = images(root, ("train",)), images(root, ("valid", "val"))
    if not train or not valid:
        ap.error("Expected YOLO folders train/images and valid/images.")
    print("GPU:", tf.config.list_physical_devices("GPU") or "not found - CPU training")
    print(f"Training: {len(train)} images; validation: {len(valid)} images")
    model = make_model(args.size)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    model.fit(make_dataset(train, args.size, True), validation_data=make_dataset(valid, args.size, False),
              epochs=args.epochs, callbacks=[
                  tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                  tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5),
              ])
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "model.keras")

    def representative():
        for x, _ in make_dataset(train[:min(200, len(train))], args.size, False):
            for image in x:
                yield [image[None]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    model_bytes = converter.convert()
    (args.out / "model_int8.tflite").write_bytes(model_bytes)
    save_firmware(model_bytes, args.out / "firmware", args.size)
    print(f"Exported {len(model_bytes) / 1024:.1f} KiB to {args.out.resolve()}")


if __name__ == "__main__":
    main()
