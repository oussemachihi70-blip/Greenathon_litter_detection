"""Challenge-format evaluation of the ESP32 FOMO model as a SEGMENTATION model.

    python standalone/seg_eval.py --dataset dataset --model output_esp32_v2/model_int8.tflite \
        --keras output_esp32_v2/model.keras --team MyTeam --out benchmarks/seg_v2.json

The model predicts, for every 8x8-pixel cell of its input, the probability that the cell is
covered by litter (trained on the rasterised polygons). That grid IS a coarse semantic mask:
  probability grid -> bilinear upsampling to 640x640 -> threshold -> connected components
  -> one instance mask per component, score = max probability inside it.

Outputs (GREENATHON Coastal-FoundationSeg):
  * mask mAP50-95 and mAP50 (pycocotools, iouType="segm"), class-agnostic "litter"
  * mIoU (litter / background, pixel level at 640x640)
  * <Team>_predictions.json in COCO results format (RLE masks) for the test split
  * INT8 vs FP32 (Keras) mask mAP -> quantization loss
  * MACs and parameter count
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fomo_lib as F  # noqa: E402

RES = 640   # dataset / challenge resolution


def gt_coco(samples: list[F.Sample], per_class: bool = False) -> COCO:
    """per_class=False: one 'litter' category (class-agnostic). True: the 7 dataset classes, ids 1..7."""
    images, anns = [], []
    aid = 1
    for iid, s in enumerate(samples, 1):
        images.append({"id": iid, "file_name": s.image.name, "width": RES, "height": RES})
        for p, cls in zip(s.polygons, s.classes):
            if len(p) < 3:
                continue
            seg = [float(v) for v in (p * RES).reshape(-1)]
            rle = mask_utils.merge(mask_utils.frPyObjects([seg], RES, RES))
            anns.append({"id": aid, "image_id": iid, "category_id": cls + 1 if per_class else 1, "segmentation": [seg],
                         "area": float(mask_utils.area(rle)), "bbox": list(map(float, mask_utils.toBbox(rle))),
                         "iscrowd": 0})
            aid += 1
    coco = COCO()
    cats = ([{"id": i + 1, "name": n} for i, n in enumerate(F.CLASS_NAMES)] if per_class
            else [{"id": 1, "name": "litter"}])
    coco.dataset = {"images": images, "annotations": anns, "categories": cats}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def upsample(prob: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(prob.astype(np.float32), mode="F").resize((RES, RES), Image.Resampling.BILINEAR))


def instances(prob: np.ndarray, thr: float, min_area: int = 64):
    """Yields (binary mask 640x640, score) per connected component of the upsampled grid."""
    up = upsample(prob)
    lab, n = ndimage.label(up >= thr, structure=np.ones((3, 3)))
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < min_area:
            continue
        yield m, float(up[m].max())


def predictions(probs: np.ndarray, thr: float, full: np.ndarray | None = None) -> list[dict]:
    """probs: [N,G,G] litter probability. full: [N,G,G,K] class probabilities of a multi-class model;
    when given, each instance gets the class with the largest mean probability inside it
    (score = litter max probability x class share), category ids 1..7."""
    res = []
    for iid, prob in enumerate(probs, 1):
        if full is not None:
            up_cls = np.stack([upsample(full[iid - 1][..., k]) for k in range(1, full.shape[-1])], -1)
        for m, score in instances(prob, thr):
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            cat = 1
            if full is not None:
                mean = up_cls[m].mean(0)
                k = int(mean.argmax())
                cat = k + 1
                score = score * float(mean[k] / max(mean.sum(), 1e-6))
            res.append({"image_id": iid, "category_id": cat, "segmentation": rle, "score": round(score, 4)})
    return res


def per_class_ap(gt: COCO, preds: list[dict]) -> dict:
    if not preds:
        return {}
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(copy.deepcopy(preds)), iouType="segm")
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"]   # [T, R, K, A, M]
    out = {}
    for ki, cid in enumerate(ev.params.catIds):
        pk = prec[:, :, ki, 0, -1]
        pk50 = prec[0, :, ki, 0, -1]
        out[gt.cats[cid]["name"]] = {"AP50_95": float(pk[pk > -1].mean()) if (pk > -1).any() else 0.0,
                                     "AP50": float(pk50[pk50 > -1].mean()) if (pk50 > -1).any() else 0.0}
    return out


def coco_map(gt: COCO, preds: list[dict]) -> dict:
    if not preds:
        return {"mask_mAP50_95": 0.0, "mask_mAP50": 0.0, "mask_mAP75": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(copy.deepcopy(preds))   # loadRes adds numpy fields in place
        ev = COCOeval(gt, dt, iouType="segm")
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    return {"mask_mAP50_95": float(s[0]), "mask_mAP50": float(s[1]), "mask_mAP75": float(s[2]),
            "mask_AP_small": float(s[3]), "mask_AP_medium": float(s[4]), "mask_AP_large": float(s[5])}


def miou(probs: np.ndarray, samples: list[F.Sample], thr: float) -> dict:
    inter = union = inter_bg = union_bg = 0
    for prob, s in zip(probs, samples):
        canvas = Image.new("L", (RES, RES), 0)
        d = ImageDraw.Draw(canvas)
        for p in s.polygons:
            if len(p) >= 3:
                d.polygon([(float(x * RES), float(y * RES)) for x, y in p], fill=1)
        gt = np.asarray(canvas, bool)
        pr = upsample(prob) >= thr
        inter += np.logical_and(gt, pr).sum()
        union += np.logical_or(gt, pr).sum()
        inter_bg += np.logical_and(~gt, ~pr).sum()
        union_bg += np.logical_or(~gt, ~pr).sum()
    iou_l, iou_b = inter / max(union, 1), inter_bg / max(union_bg, 1)
    return {"iou_litter": float(iou_l), "iou_background": float(iou_b), "mIoU": float((iou_l + iou_b) / 2)}


def complexity(keras_path: Path) -> dict:
    import tensorflow as tf
    m = tf.keras.models.load_model(keras_path, compile=False, safe_mode=False)
    macs = 0
    for layer in m.layers:
        cfg = type(layer).__name__
        if cfg not in ("Conv2D", "DepthwiseConv2D"):
            continue
        out = layer.output.shape   # (None, H, W, C)
        k = layer.kernel_size[0] * layer.kernel_size[1]
        cin = layer.input.shape[-1]
        if cfg == "Conv2D":
            macs += out[1] * out[2] * out[3] * k * cin
        else:
            macs += out[1] * out[2] * cin * k
    return {"params": int(m.count_params()), "macs": int(macs), "mmacs": macs / 1e6, "gflops": 2 * macs / 1e9}


def keras_probs(keras_path: Path, x: np.ndarray) -> np.ndarray:
    import tensorflow as tf
    m = tf.keras.models.load_model(keras_path, compile=False, safe_mode=False)
    y = m.predict(x.astype(np.float32), batch_size=64, verbose=0)
    if y.shape[-1] == 2 and not np.allclose(y.sum(-1), 1.0, atol=1e-3):   # logits
        return 1.0 / (1.0 + np.exp(y[..., 0] - y[..., 1]))
    return 1.0 - y[..., 0]   # litter = not background (binary and multi-class)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="int8 .tflite (what runs on the ESP32)")
    ap.add_argument("--keras", type=Path, default=None, help="FP32 model for the quantization-loss row")
    ap.add_argument("--name", default=None)
    ap.add_argument("--team", default="Team")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    args = ap.parse_args()

    valid, test = F.load_split(args.dataset, "valid"), F.load_split(args.dataset, "test")
    m8 = F.Int8Model(args.model)
    xv, _ = F.load_arrays(valid, m8.size, args.cache)
    xt, _ = F.load_arrays(test, m8.size, args.cache)
    gt_v, gt_t = gt_coco(valid), gt_coco(test)
    multi = m8.num_classes > 2

    pv = m8.probs(xv)
    tune = {}
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        tune[thr] = coco_map(gt_v, predictions(pv, thr))["mask_mAP50_95"]
        print(f"  valid thr {thr}: mask mAP50-95 {tune[thr]:.4f}", flush=True)
    thr = max(tune, key=tune.get)

    ft = m8.full_probs(xt)
    pt = 1.0 - ft[..., 0]
    preds = predictions(pt, thr)
    res = {"name": args.name or args.model.parent.name, "model": str(args.model), "input": m8.size,
           "grid": m8.grid, "mask_threshold": thr, "valid_threshold_search": tune,
           "test_int8": {**coco_map(gt_t, preds), **miou(pt, test, thr)},
           "n_test_images": len(test), "n_test_instances": len(gt_t.dataset["annotations"])}
    out_pred = args.out.parent / f"{args.team}_predictions_{res['name']}.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # COCO results + image list so the file can be scored without our code.
    out_pred.write_text(json.dumps(preds), encoding="utf-8")
    (args.out.parent / "test_images_index.json").write_text(json.dumps(gt_t.dataset["images"]), encoding="utf-8")
    res["predictions_file"] = str(out_pred)
    if multi:
        gt_t7 = gt_coco(test, per_class=True)
        preds7 = predictions(pt, thr, ft)
        res["test_int8_7classes"] = {**coco_map(gt_t7, preds7), "per_class": per_class_ap(gt_t7, preds7)}
        out7 = args.out.parent / f"{args.team}_predictions.json"
        out7.write_text(json.dumps(preds7), encoding="utf-8")
        (args.out.parent / "categories.json").write_text(json.dumps(gt_t7.dataset["categories"]), encoding="utf-8")
        res["predictions_file_7classes"] = str(out7)
        t7 = res["test_int8_7classes"]
        print(f"  7 classes: mask mAP50-95 {t7['mask_mAP50_95']:.4f}  mAP50 {t7['mask_mAP50']:.4f}", flush=True)
        for n, v in t7["per_class"].items():
            print(f"    {n:10s} AP50-95 {v['AP50_95']:.4f}  AP50 {v['AP50']:.4f}", flush=True)
    if args.keras and args.keras.exists():
        pk = keras_probs(args.keras, xt)
        res["test_fp32"] = {**coco_map(gt_t, predictions(pk, thr)), **miou(pk, test, thr)}
        res["quantization_loss_mask_mAP50_95"] = res["test_fp32"]["mask_mAP50_95"] - res["test_int8"]["mask_mAP50_95"]
        res["complexity"] = complexity(args.keras)
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    t = res["test_int8"]
    print(f"{res['name']}: mask mAP50-95 {t['mask_mAP50_95']:.4f}  mAP50 {t['mask_mAP50']:.4f}  "
          f"mIoU {t['mIoU']:.4f} (litter IoU {t['iou_litter']:.4f}) @ thr {thr}", flush=True)
    if "test_fp32" in res:
        print(f"  FP32 mask mAP50-95 {res['test_fp32']['mask_mAP50_95']:.4f} -> INT8 loss "
              f"{res['quantization_loss_mask_mAP50_95']:+.4f};  {res['complexity']}", flush=True)
    print("predictions:", out_pred)


if __name__ == "__main__":
    main()
