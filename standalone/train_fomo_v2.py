"""Train/export the v2 FOMO litter detector for the ESP32-S3 (full int8, TFLite Micro).

    python standalone/train_fomo_v2.py --dataset dataset --size 160 --out output_esp32_v2

Differences with v1 (train_esp32_litter.py):
  * labels: polygons parsed correctly (v1 used the first polygon vertex as the object centre)
  * target: every grid cell covered by an object, not one cell
  * backbone: MobileNetV2 alpha 0.35, ImageNet weights, cut at stride 8 (FOMO design)
  * input 160x160 (20x20 grid) by default, augmentation (flips, 90 deg rotations, colour)
  * detection threshold tuned on the validation split and written to model_config.h
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fomo_lib as F  # noqa: E402

TFLITE_TO_RESOLVER = {
    "CONV_2D": "AddConv2D", "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D", "SOFTMAX": "AddSoftmax",
    "ADD": "AddAdd", "PAD": "AddPad", "MUL": "AddMul", "RESHAPE": "AddReshape", "QUANTIZE": "AddQuantize",
    "DEQUANTIZE": "AddDequantize", "RELU6": "AddRelu6", "RELU": "AddRelu", "MEAN": "AddMean",
    "CONCATENATION": "AddConcatenation", "AVERAGE_POOL_2D": "AddAveragePool2D", "MAX_POOL_2D": "AddMaxPool2D",
    "LOGISTIC": "AddLogistic", "FULLY_CONNECTED": "AddFullyConnected",
}


NUM_OUT = 2   # set from --classes: 2 = background/litter, 8 = background + 7 classes


def make_model(size: int, alpha: float, head: int) -> tf.keras.Model:
    inp = tf.keras.Input((size, size, 3), name="image")
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0)(inp)   # MobileNetV2 expects [-1, 1]
    base = tf.keras.applications.MobileNetV2(input_tensor=x, alpha=alpha, include_top=False, weights="imagenet")
    x = base.get_layer("block_6_expand_relu").output               # stride 8 -> grid = size / 8
    x = tf.keras.layers.Conv2D(head, 1, activation="relu", name="head_conv")(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Conv2D(NUM_OUT, 1, name="head_logits")(x)
    out = tf.keras.layers.Softmax(name="probabilities")(x)
    return tf.keras.Model(inp, out, name=f"fomo_mnv2_{alpha}_{size}")


def make_loss(fg_weight: float):
    def loss(y_true, y_pred):
        ce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        return tf.reduce_mean(ce * (1.0 + (fg_weight - 1.0) * (1.0 - y_true[..., 0])))
    return loss


def to_onehot(mask: tf.Tensor) -> tf.Tensor:
    # binary: mask in {0,1}; multi-class: class map in {0..7}
    return tf.one_hot(tf.cast(tf.round(tf.cast(mask, tf.float32)), tf.int32), NUM_OUT)


def augment(x, y):
    # x uint8 [S,S,3], y float [G,G]; geometric ops applied to both (square grid).
    x = tf.cast(x, tf.float32)
    y = tf.cast(y, tf.float32)[..., None]
    if tf.random.uniform(()) < 0.5:
        x, y = tf.image.flip_left_right(x), tf.image.flip_left_right(y)
    if tf.random.uniform(()) < 0.5:
        x, y = tf.image.flip_up_down(x), tf.image.flip_up_down(y)
    k = tf.random.uniform((), 0, 4, tf.int32)
    x, y = tf.image.rot90(x, k), tf.image.rot90(y, k)
    x = x * tf.random.uniform((), 0.75, 1.25) + tf.random.uniform((), -20.0, 20.0)
    mean = tf.reduce_mean(x, axis=[0, 1], keepdims=True)
    x = (x - mean) * tf.random.uniform((), 0.8, 1.2) + mean
    gray = tf.reduce_mean(x, axis=-1, keepdims=True)
    x = gray + (x - gray) * tf.random.uniform((), 0.7, 1.3)
    return tf.clip_by_value(x, 0.0, 255.0), to_onehot(y[..., 0])


def tf_dataset(x, y, batch, training, weights=None, epochs=1, seed=0):
    if training and weights is not None:
        # Class-balanced sampling: each epoch draws len(x) images with probability ~ repeat factor.
        p = weights / weights.sum()
        idx = np.random.default_rng(seed).choice(len(x), size=len(x) * epochs, p=p)
        xc, yc = tf.constant(x), tf.constant(y)
        ds = tf.data.Dataset.from_tensor_slices(idx).map(lambda i: (tf.gather(xc, i), tf.gather(yc, i)))
        return ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), reshuffle_each_iteration=True).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), to_onehot(b)))
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


class ObjectF1(tf.keras.callbacks.Callback):
    """Validation object-level F1 (the metric we care about) at a few thresholds, each epoch."""

    def __init__(self, xv, yv, samples):
        super().__init__()
        self.xv, self.yv, self.samples = xv, yv, samples
        self.best, self.best_weights, self.history = -1.0, None, []

    def on_epoch_end(self, epoch, logs=None):
        p = 1.0 - self.model.predict(self.xv.astype(np.float32), batch_size=64, verbose=0)[..., 0]
        f1 = max(F.evaluate(p, self.samples, None, t)["object"]["f1"] for t in (0.3, 0.4, 0.5, 0.6, 0.7))
        self.history.append(f1)
        if logs is not None:
            logs["val_object_f1"] = f1
        print(f" - val_object_f1 {f1:.4f}", flush=True)
        if f1 > self.best:
            self.best, self.best_weights = f1, self.model.get_weights()


def save_firmware(model_bytes: bytes, out: Path, size: int, threshold: float, ops: list[str], arena: int,
                  class_names: list[str]):
    d = out / "firmware"
    d.mkdir(parents=True, exist_ok=True)
    items = [f"0x{b:02x}" for b in model_bytes]
    rows = "\n".join(", ".join(items[i:i + 16]) + "," for i in range(0, len(items), 16))
    (d / "model_data.h").write_text("#pragma once\nextern const unsigned char g_model[];\n"
                                    "extern const unsigned int g_model_len;\n", encoding="utf-8")
    (d / "model_data.cpp").write_text('#include "model_data.h"\n'
                                      f"alignas(16) const unsigned char g_model[] = {{\n{rows}\n}};\n"
                                      f"const unsigned int g_model_len = {len(model_bytes)};\n", encoding="utf-8")
    adds = " ".join(f"r.{TFLITE_TO_RESOLVER[o]}();" for o in ops)
    (d / "model_config.h").write_text(
        "#pragma once\n"
        f"// v2: MobileNetV2-0.35 FOMO, {size}x{size} input, threshold tuned on the validation split\n"
        f"#define MODEL_INPUT_SIZE {size}\n#define MODEL_GRID {size // 8}\n#define MODEL_CELL 8\n"
        f"#define MODEL_NUM_CLASSES {len(class_names)}\n#define MODEL_THRESHOLD {threshold:.2f}f\n"
        f"#define MODEL_ARENA_SIZE ({arena // 1024} * 1024)\n#define MODEL_NUM_OPS {len(ops)}\n"
        f"#define MODEL_REGISTER_OPS(r) do {{ {adds} }} while (0)\n"
        f"static const char* const MODEL_CLASS_NAMES[{len(class_names)}] = {{"
        + ", ".join(f'"{c}"' for c in class_names) + "};\n", encoding="utf-8")


def tflite_ops(model_bytes: bytes) -> list[str]:
    from tensorflow.lite.python import schema_py_generated as schema
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(model_bytes, 0))
    names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith("_")}
    ops = []
    for oc in m.operatorCodes:
        code = max(oc.builtinCode, oc.deprecatedBuiltinCode)
        ops.append(names[code])
    return sorted(set(ops))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("output_esp32_v2"))
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--head", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fg-weight", type=float, default=8.0)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--balance", choices=("none", "rfs"), default="rfs",
                    help="rfs = class-balanced repeat-factor sampling over the 7 original classes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", type=int, choices=(1, 7), default=1,
                    help="1 = litter vs background, 7 = the dataset classes")
    args = ap.parse_args()
    global NUM_OUT
    NUM_OUT = 2 if args.classes == 1 else 1 + len(F.CLASS_NAMES)
    class_names = ["background", "litter"] if args.classes == 1 else ["background"] + F.CLASS_NAMES
    tf.keras.utils.set_random_seed(args.seed)
    t_start = time.time()

    train, valid = F.load_split(args.dataset, "train"), F.load_split(args.dataset, "valid")
    print(f"train {len(train)}  valid {len(valid)}  size {args.size}  grid {args.size // 8}", flush=True)
    xt, yt = F.load_arrays(train, args.size, args.cache)
    xv, yv = F.load_arrays(valid, args.size, args.cache)
    if args.classes == 7:
        yt = F.load_class_maps(train, args.size, args.cache)
        yv_cls = F.load_class_maps(valid, args.size, args.cache)
        print("class cells (train):", dict(zip(class_names, np.bincount(yt.ravel(), minlength=NUM_OUT).tolist())),
              flush=True)
    else:
        yv_cls = yv
    print(f"arrays ready ({time.time() - t_start:.0f}s); positive cells {(yt > 0).mean() * 100:.1f}%", flush=True)

    weights, balance_info = None, {}
    if args.balance == "rfs":
        weights, balance_info = F.repeat_factors(train)
        balance_info["before"] = F.class_counts(train)
        balance_info["after_expected_per_epoch"] = F.class_counts(train, weights * len(train) / weights.sum())
        print("class repeat factors:", dict(zip(F.CLASS_NAMES, np.round(balance_info["class_repeat"], 2))), flush=True)

    model = make_model(args.size, args.alpha, args.head)
    print(f"params {model.count_params():,}", flush=True)
    steps = int(np.ceil(len(xt) / args.batch)) * args.epochs
    sched = tf.keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.02)
    model.compile(optimizer=tf.keras.optimizers.Adam(sched), loss=make_loss(args.fg_weight))
    f1cb = ObjectF1(xv, yv, valid)
    train_ds = tf_dataset(xt, yt, args.batch, True, weights, args.epochs, args.seed)
    hist = model.fit(train_ds, validation_data=tf_dataset(xv, yv_cls, 64, False), epochs=args.epochs,
                     steps_per_epoch=int(np.ceil(len(xt) / args.batch)) if weights is not None else None,
                     callbacks=[f1cb], verbose=2)
    model.set_weights(f1cb.best_weights)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "model.keras")

    rep_idx = np.random.default_rng(0).choice(len(xt), 300, replace=False)

    def representative():
        for i in rep_idx:
            yield [xt[i:i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    model_bytes = conv.convert()
    tfl = args.out / "model_int8.tflite"
    tfl.write_bytes(model_bytes)

    # Threshold on the validation split with the INT8 model (what runs on the ESP32).
    m8 = F.Int8Model(tfl)
    sweep = F.sweep(m8.probs(xv), valid, yv)
    best = max(sweep, key=lambda r: r["object"]["f1"])
    ops = tflite_ops(model_bytes)
    # Arena estimate: sum of the two largest int8 activations x 2 (TFLM planner + ESP-NN scratch).
    import tensorflow as _tf
    it = _tf.lite.Interpreter(str(tfl))
    it.allocate_tensors()
    acts = sorted((int(np.prod(d["shape"])) for d in it.get_tensor_details()
                   if d["dtype"] == np.int8 and len(d["shape"]) == 4 and d["shape"][0] == 1), reverse=True)
    arena = int((acts[0] + acts[1]) * 2 + 64 * 1024)
    save_firmware(model_bytes, args.out, args.size, best["threshold"], ops, arena, class_names)
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "balance": balance_info,
              "params": int(model.count_params()),
              "tflite_bytes": len(model_bytes), "ops": ops, "arena_estimate": arena,
              "best_threshold_valid": best["threshold"], "valid_at_best": best,
              "val_object_f1_per_epoch": f1cb.history,
              "loss": [float(v) for v in hist.history["loss"]], "val_loss": [float(v) for v in hist.history["val_loss"]],
              "train_minutes": (time.time() - t_start) / 60}
    (args.out / "training_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    o = best["object"]
    print(f"INT8 valid @ {best['threshold']:.2f}: P {o['precision']:.3f} R {o['recall']:.3f} F1 {o['f1']:.3f}; "
          f"{len(model_bytes) / 1024:.1f} KiB, ops {ops}, arena est {arena // 1024} KiB; "
          f"{report['train_minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
