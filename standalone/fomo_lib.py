"""Shared code for the v2 FOMO litter detector: dataset loading, targets, metrics.

The Roboflow export stores every object as a POLYGON (YOLO segmentation format:
``class x1 y1 x2 y2 ...``). The v1 trainer read fields 1 and 2 as the box centre, which is
really the first polygon vertex. Here polygons are parsed properly:

* training target  = grid cells covered by the polygon (plus the centroid cell)
* evaluation truth = polygon bounding boxes, one object per polygon

Object-level metric (FOMO style): positive cells (p >= threshold) are grouped into
8-connected regions; a region is a true positive when its probability-weighted centroid
falls inside a not-yet-matched ground-truth box (enlarged by half a grid cell).
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMG_EXT = {".jpg", ".jpeg", ".png"}


# ----------------------------------------------------------------------------- labels
@dataclass
class Sample:
    image: Path
    polygons: list[np.ndarray] = field(default_factory=list)   # each (N, 2), normalized x,y
    classes: list[int] = field(default_factory=list)          # original class id per polygon

    @property
    def boxes(self) -> np.ndarray:
        if not self.polygons:
            return np.zeros((0, 4), np.float32)
        return np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in self.polygons],
                        np.float32)


def parse_label(path: Path, with_classes: bool = False):
    polys, cls = [], []
    if not path.exists():
        return (polys, cls) if with_classes else polys
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) < 5:
            continue
        v = np.array(list(map(float, f[1:])), np.float32)
        if len(f) == 5:   # plain YOLO box: xc yc w h -> rectangle polygon
            xc, yc, w, h = v
            v = np.array([xc - w / 2, yc - h / 2, xc + w / 2, yc - h / 2, xc + w / 2, yc + h / 2, xc - w / 2, yc + h / 2])
        polys.append(np.clip(v.reshape(-1, 2), 0.0, 1.0))
        cls.append(int(float(f[0])))
    return (polys, cls) if with_classes else polys


def load_split(root: Path, split: str) -> list[Sample]:
    img_dir = root / split / "images"
    lab_dir = root / split / "labels"
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    return [Sample(p, *parse_label(lab_dir / (p.stem + ".txt"), with_classes=True)) for p in files]


CLASS_NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]


def repeat_factors(samples: list[Sample], t: float | None = None) -> tuple[np.ndarray, dict]:
    """Repeat-factor sampling (LVIS style, inverse frequency): r(c) = clip(t / f(c), 1, 8), f(c) = fraction
    of images containing class c, r(image) = max r(c) over its classes. t = frequency of the most common
    class, so rare classes are drawn up to 8x more often. Used as sampling weights (epoch size unchanged)."""
    n = len(samples)
    nc = len(CLASS_NAMES)
    img_freq = np.array([sum(c in s.classes for s in samples) / n for c in range(nc)])
    t = float(img_freq.max()) if t is None else t
    r_c = np.clip(t / np.maximum(img_freq, 1e-6), 1.0, 8.0)
    r_img = np.array([max([r_c[c] for c in set(s.classes)] or [1.0]) for s in samples])
    return r_img, {"t": t, "image_freq": img_freq.tolist(), "class_repeat": r_c.tolist()}


def class_counts(samples: list[Sample], weights: np.ndarray | None = None) -> dict:
    w = np.ones(len(samples)) if weights is None else weights
    inst = np.zeros(len(CLASS_NAMES))
    imgs = np.zeros(len(CLASS_NAMES))
    for s, wi in zip(samples, w):
        for c in s.classes:
            inst[c] += wi
        for c in set(s.classes):
            imgs[c] += wi
    return {"instances": dict(zip(CLASS_NAMES, inst.round(1).tolist())),
            "images": dict(zip(CLASS_NAMES, imgs.round(1).tolist()))}


def target_grid(sample: Sample, grid: int, supersample: int = 8, min_cover: float = 0.3) -> np.ndarray:
    """Binary litter mask (grid, grid): cell positive if >= min_cover of it lies in a polygon."""
    n = grid * supersample
    canvas = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(canvas)
    for p in sample.polygons:
        if len(p) >= 3:
            draw.polygon([(float(x * n), float(y * n)) for x, y in p], fill=255)
    cover = np.asarray(canvas, np.float32).reshape(grid, supersample, grid, supersample).mean(axis=(1, 3)) / 255.0
    mask = (cover >= min_cover).astype(np.float32)
    for b in sample.boxes:   # always mark the box-centre cell (small objects)
        gx = min(grid - 1, int((b[0] + b[2]) / 2 * grid))
        gy = min(grid - 1, int((b[1] + b[3]) / 2 * grid))
        mask[gy, gx] = 1.0
    return mask


def class_grid(sample: Sample, grid: int, supersample: int = 8, min_cover: float = 0.3) -> np.ndarray:
    """Class map (grid, grid) uint8: 0 = background, c+1 = original class c (largest coverage wins)."""
    n = grid * supersample
    nc = len(CLASS_NAMES)
    cover = np.zeros((nc, grid, grid), np.float32)
    for poly, c in zip(sample.polygons, sample.classes):
        if len(poly) < 3 or not 0 <= c < nc:
            continue
        canvas = Image.new("L", (n, n), 0)
        ImageDraw.Draw(canvas).polygon([(float(x * n), float(y * n)) for x, y in poly], fill=255)
        cv = np.asarray(canvas, np.float32).reshape(grid, supersample, grid, supersample).mean(axis=(1, 3)) / 255.0
        cover[c] = np.maximum(cover[c], cv)
    out = np.where(cover.max(0) >= min_cover, cover.argmax(0) + 1, 0).astype(np.uint8)
    for b, c in zip(sample.boxes, sample.classes):   # box-centre cell always labelled (small objects)
        gx = min(grid - 1, int((b[0] + b[2]) / 2 * grid))
        gy = min(grid - 1, int((b[1] + b[3]) / 2 * grid))
        if out[gy, gx] == 0:
            out[gy, gx] = c + 1
    return out


def load_class_maps(samples: list[Sample], size: int, cache_dir: Path | None = None) -> np.ndarray:
    grid = size // 8
    key = hashlib.sha1(("|".join(str(s.image) for s in samples) + f"@{size}cls").encode()).hexdigest()[:16]
    cache = cache_dir / f"classes_{size}_{key}.npy" if cache_dir else None
    if cache and cache.exists():
        return np.load(cache)
    y = np.stack([class_grid(s, grid) for s in samples])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, y)
    return y


# ----------------------------------------------------------------------------- images
def load_image(path: Path, size: int) -> np.ndarray:
    # Same as the firmware: full decode, then PIL BILINEAR resize to size x size.
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), np.uint8)


def load_arrays(samples: list[Sample], size: int, cache_dir: Path | None = None, workers: int = 12):
    """Returns (images uint8 [N,S,S,3], masks float32 [N,G,G]). Cached as .npz when cache_dir is set."""
    grid = size // 8
    key = hashlib.sha1(("|".join(str(s.image) for s in samples) + f"@{size}v2").encode()).hexdigest()[:16]
    cache = cache_dir / f"arrays_{size}_{key}.npz" if cache_dir else None
    if cache and cache.exists():
        d = np.load(cache)
        return d["x"], d["y"]
    with ThreadPoolExecutor(workers) as ex:
        x = np.stack(list(ex.map(lambda s: load_image(s.image, size), samples)))
    y = np.stack([target_grid(s, grid) for s in samples])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, x=x, y=y)
    return x, y


# ----------------------------------------------------------------------------- metrics
def regions(prob: np.ndarray, thr: float) -> list[tuple[float, float, float]]:
    """8-connected regions of cells >= thr. Returns (cx, cy, max_p), centroid normalized 0..1."""
    g = prob.shape[0]
    pos = prob >= thr
    seen = np.zeros_like(pos)
    out = []
    for sy in range(g):
        for sx in range(g):
            if not pos[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            sw = swx = swy = mp = 0.0
            while stack:
                y, x = stack.pop()
                p = float(prob[y, x])
                sw += p
                swx += p * (x + 0.5)
                swy += p * (y + 0.5)
                mp = max(mp, p)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < g and 0 <= nx < g and pos[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            out.append((swx / sw / g, swy / sw / g, mp))
    return out


def match_objects(prob: np.ndarray, boxes: np.ndarray, thr: float) -> tuple[int, int, int]:
    """Returns (tp, fp, fn) for one image."""
    g = prob.shape[0]
    margin = 0.5 / g
    preds = sorted(regions(prob, thr), key=lambda r: -r[2])
    used = np.zeros(len(boxes), bool)
    tp = 0
    for cx, cy, _ in preds:
        best, best_d = -1, 1e9
        for i, b in enumerate(boxes):
            if used[i]:
                continue
            if b[0] - margin <= cx <= b[2] + margin and b[1] - margin <= cy <= b[3] + margin:
                d = (cx - (b[0] + b[2]) / 2) ** 2 + (cy - (b[1] + b[3]) / 2) ** 2
                if d < best_d:
                    best, best_d = i, d
        if best >= 0:
            used[best] = True
            tp += 1
    return tp, len(preds) - tp, int((~used).sum())


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def evaluate(probs: np.ndarray, samples: list[Sample], masks: np.ndarray | None, thr: float) -> dict:
    """Object-level and cell-level metrics over a dataset. probs: [N,G,G] litter probability."""
    tp = fp = fn = 0
    for prob, s in zip(probs, samples):
        a, b, c = match_objects(prob, s.boxes, thr)
        tp, fp, fn = tp + a, fp + b, fn + c
    res = {"threshold": thr, "object": prf(tp, fp, fn)}
    if masks is not None:
        pred = probs >= thr
        gt = masks > 0.5
        res["cell"] = prf(int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum()))
    return res


def sweep(probs, samples, masks, thresholds=None) -> list[dict]:
    thresholds = thresholds if thresholds is not None else [round(t, 2) for t in np.arange(0.1, 0.96, 0.05)]
    return [evaluate(probs, samples, masks, t) for t in thresholds]


# ----------------------------------------------------------------------------- TFLite
class Int8Model:
    """Runs an int8 .tflite exactly like the firmware: q = round(pixel/scale)+zp, softmax if logits."""

    def __init__(self, path: Path):
        import tensorflow as tf
        self.it = tf.lite.Interpreter(str(path), num_threads=8)
        self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]
        self.o = self.it.get_output_details()[0]
        self.size = int(self.i["shape"][1])
        self.grid = int(self.o["shape"][1])
        self.num_classes = int(self.o["shape"][-1])   # 2 = binary, 8 = background + 7 classes
        s, z = self.o["quantization"]
        self.is_prob = abs(s - 1 / 256) < 1e-6 and z == -128

    def full_probs(self, x_uint8: np.ndarray) -> np.ndarray:
        """[N, G, G, K] class probabilities (softmax applied if the model outputs logits)."""
        si, zi = self.i["quantization"]
        so, zo = self.o["quantization"]
        out = np.empty((len(x_uint8), self.grid, self.grid, self.num_classes), np.float32)
        for n, img in enumerate(x_uint8):
            q = np.clip(np.round(img.astype(np.float32) / si) + zi, -128, 127).astype(np.int8)
            self.it.set_tensor(self.i["index"], q[None])
            self.it.invoke()
            y = (self.it.get_tensor(self.o["index"])[0].astype(np.float32) - zo) * so
            if not self.is_prob:
                e = np.exp(y - y.max(-1, keepdims=True))
                y = e / e.sum(-1, keepdims=True)
            out[n] = y
        return out

    def probs(self, x_uint8: np.ndarray) -> np.ndarray:
        """[N, G, G] litter probability = 1 - P(background) (= P(litter) for a binary model)."""
        return 1.0 - self.full_probs(x_uint8)[..., 0]
