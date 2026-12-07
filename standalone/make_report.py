"""Build the benchmark report (charts + markdown) from the benchmark JSON files.

    python standalone/make_report.py --bench benchmarks --dataset dataset
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fomo_lib as F  # noqa: E402

C_OLD, C_OLD2, C_NEW = "#9aa0a6", "#c2a46b", "#1a7f5a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


C_V3 = "#2b6cb0"


def color(name: str) -> str:
    if name.startswith("v3"):
        return C_V3
    return C_NEW if name.startswith("v2") else (C_OLD2 if "older" in name else C_OLD)


def order(n: str):
    return ({"v1": 0, "v2": 1, "v3": 2}.get(n[:2], 9), "older" not in n, n)


def device_metrics(dev: dict, samples_by_name: dict, thr: float) -> dict:
    rows = [r for r in dev["images"] if "grid" in r]
    probs = np.array([r["grid"] for r in rows], np.float32)
    samples = [samples_by_name[r["image"]] for r in rows]
    return F.evaluate(probs, samples, None, thr)["object"]


def challenge_section(B: Path, devs: dict, models: dict) -> list[str]:
    """GREENATHON Coastal-FoundationSeg metrics: P1 balance, P4 masks, P5 board, quantization, complexity."""
    L = ["", "# GREENATHON Coastal-FoundationSeg metrics (embedded model)", ""]
    segs = {}
    for f in sorted(B.glob("seg_*.json")):
        d = json.loads(f.read_text())
        segs[d["name"]] = d
    steps = [("v1 current (96px)", "v1_current", "v1 (team baseline): 4-layer CNN 96 px, labels = first polygon vertex"),
             ("v2 binary (160px)", "v2_binary", "+ correct polygon labels, MobileNetV2-0.35 ImageNet (FOMO), 160 px, augmentation"),
             ("v3 7-class balanced (160px)", "v3_7class", "+ 7 classes + class-balanced sampling (P1)")]
    if any(k in models for k, _, _ in steps):
        L += ["## Ablation (test set, int8, measured contribution of each change)", "",
              "| Step | Change | Object F1 | mask mAP50-95 | mask mAP50 | mIoU |", "|---|---|---|---|---|---|"]
        prev = None
        for k, sname, label in steps:
            if k not in models:
                continue
            f1 = models[k]["test_at_best"]["object"]["f1"]
            sg = segs.get(sname, {}).get("test_int8", {})
            row = (f1, sg.get("mask_mAP50_95"), sg.get("mask_mAP50"), sg.get("mIoU"))
            fmt = lambda v, pv: "n/a" if v is None else (f"{v:.3f}" + (f" ({v - pv:+.3f})" if pv is not None else ""))
            L.append(f"| {k} | {label} | " + " | ".join(fmt(v, None if prev is None else pv)
                                                       for v, pv in zip(row, prev or (None,) * 4)) + " |")
            prev = row
        L += ["", "Class-agnostic metrics (all litter merged) so the three models are comparable; v3's 7-class "
              "mask mAP is in the P4 table below.", ""]
    if segs:
        L += ["## P4: segmentation on the test set (masks from the FOMO grid)", "",
              "| Model | mask mAP50-95 (litter) | mask mAP50 | mIoU | litter IoU | mask mAP50-95 (7 classes) | mAP50 (7 classes) |",
              "|---|---|---|---|---|---|---|"]
        for n, d in segs.items():
            t = d["test_int8"]
            t7 = d.get("test_int8_7classes")
            L.append(f"| {n} | {t['mask_mAP50_95']:.4f} | {t['mask_mAP50']:.4f} | {t['mIoU']:.4f} | {t['iou_litter']:.4f} | "
                     f"{t7['mask_mAP50_95']:.4f} | {t7['mask_mAP50']:.4f} |" if t7 else
                     f"| {n} | {t['mask_mAP50_95']:.4f} | {t['mask_mAP50']:.4f} | {t['mIoU']:.4f} | {t['iou_litter']:.4f} | n/a (binary) | n/a |")
        for n, d in segs.items():
            pc_ = d.get("test_int8_7classes", {}).get("per_class")
            if pc_:
                L += ["", f"Per-class mask AP ({n}):", "", "| Class | AP50-95 | AP50 |", "|---|---|---|"]
                L += [f"| {c} | {v['AP50_95']:.4f} | {v['AP50']:.4f} |" for c, v in pc_.items()]
        L += ["", "Masks: litter-probability grid (cell = 8x8 model pixels) upsampled bilinearly to 640x640, thresholded "
              "(threshold chosen on the validation split by mask mAP), connected components = instances. COCO "
              "evaluation with pycocotools (iouType=segm). The masks are coarse by design (20x20 grid on a "
              "microcontroller), which caps the IoU-based mAP; mIoU = mean of litter and background IoU.", ""]
        L += ["## P5: quantization loss and complexity", "",
              "| Model | Params | MACs | FP32 mask mAP50-95 | INT8 mask mAP50-95 | INT8 loss | INT8 model size |",
              "|---|---|---|---|---|---|---|"]
        for n, d in segs.items():
            if "test_fp32" in d:
                c = d["complexity"]
                L.append(f"| {n} | {c['params']:,} | {c['mmacs']:.1f} M | {d['test_fp32']['mask_mAP50_95']:.4f} | "
                         f"{d['test_int8']['mask_mAP50_95']:.4f} | {-d['quantization_loss_mask_mAP50_95']:+.4f} | "
                         f"{Path(d['model']).stat().st_size / 1024:.1f} KiB |")
        L.append("")
    if devs:
        L += ["## P5: measured on the ESP32-S3 (microcontroller category)", "",
              "| Metric | " + " | ".join(devs) + " |", "|---|" + "---|" * len(devs)]
        rows = [("Board", "board"), ("Model format", "model_format"), ("Input", "input_image"),
                ("Latency p50 (ms)", "latency_p50_ms"), ("Latency p95 (ms)", "latency_p95_ms"),
                ("FPS on the board", "fps_on_board"), ("FPS end-to-end incl. USB transfer", "fps_end_to_end_usb"),
                ("NN inference p50 (ms)", "nn_inference_p50_ms"), ("Model size (bytes)", "model_size_bytes"),
                ("Tensor arena used (bytes)", "tensor_arena_used_bytes"), ("PSRAM used (bytes)", "psram_used_bytes"),
                ("Internal heap free (bytes)", "internal_heap_free_bytes"), ("Chip temp start (C)", "temp_c_start"),
                ("Chip temp end (C)", "temp_c_end"), ("Throttling", "throttling"), ("Power (W, USB meter)", "power_w"),
                ("Energy (J/image)", "energy_j_per_image"), ("FPS/W", "fps_per_w")]
        for label, key in rows:
            vals = []
            for d in devs.values():
                v = d["summary"].get("jury", {}).get(key)
                vals.append("to measure (USB wattmeter)" if v is None and key in ("power_w", "energy_j_per_image", "fps_per_w")
                            else ("n/a" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))))
            L.append(f"| {label} | " + " | ".join(vals) + " |")
        q = B / "device_v3_decode_quarter.json"
        if q.exists() and "v3 7-class balanced (160px)" in models:
            dq = json.loads(q.read_text())
            L += ["", "JPEG decode trade-off (v3, same 200 test images): direct 1/4-scale DCT decode = "
                  f"{dq['summary']['esp32_total_ms']['p50']:.0f} ms p50 but object F1 0.657 on the board (PC 0.715); "
                  "1/2-scale decode + exact bilinear resize (kept) = F1 0.709, i.e. the board matches the PC. Both are in the "
                  "same FPS/latency scoring bands, so the accurate pipeline was kept."]
        L += ["", "Scoring grid (microcontroller): FPS >=5 / 2-5 / 0.5-2 / <0.5; p95 <300 / 300-1000 / >1000 ms. "
              "Latency = everything on the chip for one 640x640 JPEG (validation, 1/4-scale JPEG decode, quantization, "
              "inference, post-processing). Energy: run tools/benchmark_device.py with --watts <USB meter reading>.", ""]
    tr = None
    for n in models:
        if n.startswith("v3"):
            tp = Path(models[n]["path"]).parent / "training_report.json"
            tr = json.loads(tp.read_text()) if tp.exists() else None
    if tr and tr.get("balance", {}).get("before"):
        bal = tr["balance"]
        before = bal["before"]["instances"]
        after = bal["after_expected_per_epoch"]["instances"]
        cls = list(before)
        fig, ax = plt.subplots(figsize=(7, 3))
        x = np.arange(len(cls))
        ax.bar(x - 0.2, [before[c] for c in cls], 0.4, label="before (original train split)", color=C_OLD)
        ax.bar(x + 0.2, [after[c] for c in cls], 0.4, label="after (class-balanced sampling, per epoch)", color=C_NEW)
        ax.set_xticks(x, cls)
        ax.set_ylabel("object instances")
        ax.set_title("P1: class distribution before / after balancing")
        ax.legend(frameon=False, fontsize=8)
        fig.savefig(B / "chart_class_balance.png")
        plt.close(fig)
        ratio_b = max(before.values()) / max(min(before.values()), 1)
        ratio_a = max(after.values()) / max(min(after.values()), 1)
        L += ["## P1: dataset balancing", "",
              "| Class | Instances before | Instances per epoch after | Repeat factor |", "|---|---|---|---|"]
        L += [f"| {c} | {before[c]:.0f} | {after[c]:.0f} | {r:.2f} |" for c, r in zip(cls, bal["class_repeat"])]
        L += ["", f"Most/least frequent class ratio: {ratio_b:.1f}x before, {ratio_a:.1f}x after. Method: repeat-factor "
              "sampling (inverse image frequency, capped at 8x): each epoch draws as many images as the train split, "
              "with probability proportional to the largest repeat factor of the classes it contains. Validation and "
              "test splits are untouched (never-seen images).", "", "![balance](chart_class_balance.png)", ""]
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=Path("benchmarks"))
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    args = ap.parse_args()
    B = args.bench
    # Merge every pc_metrics*.json found (v1 now, v2 after training); later files win.
    files = sorted(B.glob("pc_metrics*.json"))
    if not files:
        sys.exit(f"No pc_metrics*.json in {B.resolve()}: run standalone/benchmark_models.py first.")
    pc = {}
    models = {}
    for f in files:
        d = json.loads(f.read_text())
        models.update(d["models"])
        pc = {**pc, **{k: v for k, v in d.items() if k != "models"}}
    pc["models"] = models
    names = sorted(models, key=order)   # v1 older, v1 current, v2, v3
    print("models:", ", ".join(names))
    test = F.load_split(args.dataset, "test")
    by_name = {s.image.name: s for s in test}
    devs = {}
    for tag, prefix in (("v1", "v1 current"), ("v2", "v2"), ("v3", "v3")):
        name = next((n for n in names if n.startswith(prefix)), None)
        p = B / f"device_{tag}.json"
        if name and p.exists():
            devs[name] = json.loads(p.read_text())

    # ---- 1. accuracy bars
    fig, ax = plt.subplots(figsize=(7, 3.4))
    metrics = ["precision", "recall", "f1"]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        o = models[n]["test_at_best"]["object"]
        vals = [o[m] for m in metrics]
        xs = np.arange(3) + (i - (len(names) - 1) / 2) * w
        b = ax.bar(xs, vals, w * 0.92, label=n, color=color(n))
        ax.bar_label(b, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(range(3), ["Precision", "Recall", "F1 score"])
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Object-level detection on the test set ({pc['n_test']} images, {pc['n_test_objects']} objects)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(B / "chart_accuracy.png")
    plt.close(fig)

    # ---- 2. precision-recall curves (threshold sweep)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    for n in names:
        sw = models[n]["test_sweep"]
        r = [s["object"]["recall"] for s in sw]
        p = [s["object"]["precision"] for s in sw]
        ax.plot(r, p, "-o", ms=3, color=color(n), label=n)
        b = models[n]["test_at_best"]["object"]
        ax.plot([b["recall"]], [b["precision"]], "*", ms=12, color=color(n))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Precision / recall vs threshold (star = chosen)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(B / "chart_pr_curve.png")
    plt.close(fig)

    # ---- 3. ESP32 latency breakdown
    if devs:
        fig, ax = plt.subplots(figsize=(7, 2.6))
        stages = [("decode_ms", "JPEG decode + resize", "#7aa6c2"), ("quantize_ms", "quantize", "#c9c9c9"),
                  ("inference_ms", "neural network", C_NEW), ("postprocess_ms", "post-process", "#e0a458")]
        labels = list(devs)
        for yi, n in enumerate(labels):
            left = 0
            for key, lab, col in stages:
                v = devs[n]["summary"][key]["median"]
                ax.barh(yi, v, left=left, color=col, label=lab if yi == 0 else None, height=0.55)
                if v > 25:
                    ax.text(left + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white")
                left += v
            ax.text(left + 8, yi, f"{devs[n]['summary']['esp32_total_ms']['median']:.0f} ms total", va="center", fontsize=8)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("milliseconds on the ESP32-S3 (median)")
        ax.set_title("Where the time goes on the ESP32-S3 (per image)")
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
        ax.set_xlim(0, max(d["summary"]["esp32_total_ms"]["median"] for d in devs.values()) * 1.25)
        fig.savefig(B / "chart_esp32_latency.png")
        plt.close(fig)

    # ---- 4. training curve
    v2 = [n for n in names if n.startswith("v3")] + [n for n in names if n.startswith("v2")]   # newest first
    tr_path = Path(models[v2[0]]["path"]).parent / "training_report.json" if v2 else None
    tr = json.loads(tr_path.read_text()) if tr_path and tr_path.exists() else None
    if tr:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(1, len(tr["val_object_f1_per_epoch"]) + 1), tr["val_object_f1_per_epoch"], color=C_NEW)
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation object F1")
        ax.set_title("v2 training (validation F1 per epoch)")
        fig.savefig(B / "chart_training.png")
        plt.close(fig)

    # ---- 5. example detections: GT boxes + v1 vs v2 positive cells
    examples = [s for s in test if 1 <= len(s.polygons) <= 4][:: max(1, len(test) // 40)][:4]
    shown = [n for n in names if n.startswith("v1 current")][:1] + v2[:1]
    shown = shown if len(shown) == 2 else names[-2:]
    m_objs = {n: F.Int8Model(Path(models[n]["path"])) for n in shown}
    tiles = []
    for s in examples:
        row = []
        for n, m in m_objs.items():
            img = Image.open(s.image).convert("RGB").resize((320, 320))
            prob = m.probs(F.load_image(s.image, m.size)[None])[0]
            thr = models[n]["best_threshold_valid"]
            ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            cs = 320 / m.grid
            for gy, gx in zip(*np.where(prob >= thr)):
                d.rectangle([gx * cs, gy * cs, (gx + 1) * cs - 1, (gy + 1) * cs - 1], fill=(255, 40, 40, 110))
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
            d = ImageDraw.Draw(img)
            for b in s.boxes:
                d.rectangle([b[0] * 320, b[1] * 320, b[2] * 320, b[3] * 320], outline=(255, 230, 0), width=2)
            d.rectangle([0, 0, 320, 16], fill=(0, 0, 0))
            d.text((4, 2), f"{n}  (thr {thr:.2f})", fill=(255, 255, 255))
            row.append(img)
        tiles.append(row)
    if tiles:
        sheet = Image.new("RGB", (326 * len(tiles[0]) - 6, 326 * len(tiles) - 6), (255, 255, 255))
        for r, row in enumerate(tiles):
            for c, im in enumerate(row):
                sheet.paste(im, (c * 326, r * 326))
        sheet.save(B / "examples_v1_vs_v2.jpg", quality=90)

    # ---- markdown
    L = ["# Benchmarks: ESP32-S3 litter detector (v1 / v2 / v3)", ""]
    L += [f"Test set: **{pc['n_test']} drone images, {pc['n_test_objects']} litter objects** "
          f"(Tunisian Mediterranean coastal litter dataset, test split). Threshold chosen on the "
          f"validation split ({pc['n_valid']} images), then fixed for the test set.", ""]
    L += ["## Accuracy (object level, int8 model)", "",
          "| Model | Input | Threshold | Precision | Recall | F1 | Cell F1 | Model size |",
          "|---|---|---|---|---|---|---|---|"]
    for n in names:
        m = models[n]
        o, c = m["test_at_best"]["object"], m["test_at_best"]["cell"]
        L.append(f"| {n} | {m['input']}x{m['input']} | {m['best_threshold_valid']:.2f} | {o['precision']:.3f} | "
                 f"{o['recall']:.3f} | **{o['f1']:.3f}** | {c['f1']:.3f} | {m['size_bytes'] / 1024:.1f} KiB |")
    L += ["", "TP/FP/FN at the chosen threshold:", ""]
    for n in names:
        o = models[n]["test_at_best"]["object"]
        L.append(f"- {n}: {o['tp']} found, {o['fp']} false alarms, {o['fn']} missed")
    if devs:
        L += ["", "## On the ESP32-S3 (measured on the board)", "",
              "| Model | Images | Inference (NN) | JPEG decode+resize | ESP32 total | PC round trip (USB) | Arena | Object F1 from board outputs |",
              "|---|---|---|---|---|---|---|---|"]
        for n, d in devs.items():
            sm = d["summary"]
            f1 = device_metrics(d, by_name, models[n]["best_threshold_valid"])
            L.append(f"| {n} | {d['n_images'] - d['n_errors']} | {sm['inference_ms']['median']:.1f} ms | "
                     f"{sm['decode_ms']['median']:.0f} ms | {sm['esp32_total_ms']['median']:.0f} ms | "
                     f"{sm['round_trip_ms']['median'] / 1000:.2f} s | {d['device']['arena_used'] / 1024:.0f} KiB | "
                     f"{f1['f1']:.3f} (P {f1['precision']:.2f} / R {f1['recall']:.2f}) |")
        L += ["", "Medians over the first images of the test split. *ESP32 total* = validation + decode + resize + "
              "quantization + inference + post-processing on the chip; the round trip adds the USB serial transfer "
              "of the JPEG (921600 baud)."]
    L += ["", "## Metric definition", "",
          "FOMO outputs a grid of litter probabilities (one cell = 8x8 input pixels). Cells above the threshold are "
          "grouped into 8-connected regions; a region counts as a correct detection (TP) when its centroid falls "
          "inside a ground-truth object box (enlarged by half a cell) that is not already matched. Unmatched regions "
          "are false positives, unmatched objects are misses. *Cell F1* compares positive cells with the cells "
          "covered by the labelled polygons.", ""]
    if tr:
        L += ["## Final model training (v3)", "",
              f"- MobileNetV2 (alpha 0.35, ImageNet weights) cut at stride 8 + 1x1 head, {tr['params']:,} parameters",
              f"- input {tr['args']['size']}x{tr['args']['size']}, {len(tr['val_object_f1_per_epoch'])} epochs, "
              f"CPU training {tr['train_minutes']:.0f} min, full-int8 export ({tr['tflite_bytes'] / 1024:.0f} KiB)",
              "- polygon labels rasterised to grid cells; flips, 90 deg rotations, brightness/contrast/saturation",
              f"- operators: {', '.join(tr['ops'])}", ""]
    L += ["## Charts", "", "![accuracy](chart_accuracy.png)", "", "![pr](chart_pr_curve.png)", ""]
    if devs:
        L += ["![latency](chart_esp32_latency.png)", ""]
    if tr:
        L += ["![training](chart_training.png)", ""]
    L += ["Examples (yellow = ground truth, red = cells detected as litter):", "", "![examples](examples_v1_vs_v2.jpg)", ""]
    if not v2:
        L.insert(2, "> v2 not benchmarked yet: this report only contains the v1 baseline.\n")
    L += challenge_section(B, devs, models)
    (B / "BENCHMARKS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:30]))
    print("\nwritten:", ", ".join(sorted(p.name for p in B.iterdir() if p.suffix in (".md", ".png", ".jpg"))))


if __name__ == "__main__":
    main()
