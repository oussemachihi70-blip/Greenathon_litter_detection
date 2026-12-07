"""JPEG checks before sending, and drawing of the ESP32 results (Pillow only, no Qt).

The PC never runs the model. It only:
  * validates the selected file and, if the user allows it, re-encodes JPEG types the ESP32
    decoder does not support (progressive, CMYK, ...) as baseline JPEG;
  * draws the cells/regions returned by the ESP32 on the original image.

Orientation: like the training script (PIL Image.open without exif_transpose), the ESP32
ignores the EXIF orientation tag, so images are shown exactly as stored in the file.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:  # pragma: no cover
    from . import protocol as P
except ImportError:  # pragma: no cover
    import protocol as P  # type: ignore

JPEG_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".jfif"}
SOF_NAMES = {0xC0: "baseline", 0xC1: "extended sequential", 0xC2: "progressive", 0xC3: "lossless",
             0xC5: "hierarchical", 0xC6: "hierarchical progressive", 0xC7: "hierarchical lossless",
             0xC9: "arithmetic", 0xCA: "arithmetic progressive", 0xCB: "arithmetic lossless",
             0xCD: "arithmetic hierarchical", 0xCE: "arithmetic hierarchical progressive",
             0xCF: "arithmetic hierarchical lossless"}

CELL_COLOR = (255, 40, 40)          # litter cells
REGION_COLOR = (255, 215, 0)        # approximate regions
# Region outline/label colour per material (7-class model).
MATERIAL_COLORS = {
    "Plastic": (0, 170, 255), "Metal": (255, 120, 0), "Glass": (80, 230, 120), "Cardboard": (205, 140, 70),
    "Fabrics": (230, 90, 220), "Wood": (150, 95, 40), "Other": (255, 215, 0),
}


def region_color(r) -> tuple:
    return MATERIAL_COLORS.get(getattr(r, "material", ""), REGION_COLOR)
LABEL_BG = (0, 0, 0, 170)


@dataclass
class JpegCheck:
    path: Path
    size_bytes: int = 0
    width: int = 0
    height: int = 0
    mode: str = ""
    sof: int | None = None
    progressive: bool = False
    exif_orientation: int = 1
    errors: list[str] = field(default_factory=list)       # cannot be sent as is
    warnings: list[str] = field(default_factory=list)
    needs_conversion: bool = False                         # sendable only after re-encoding

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def jpeg_type(self) -> str:
        return SOF_NAMES.get(self.sof, "unknown") if self.sof is not None else "unknown"


def read_sof(data: bytes) -> tuple[int | None, int, int, int]:
    """(SOF marker, width, height, components) by walking JPEG markers; marker None if absent."""
    if len(data) < 4 or data[:2] != b"\xFF\xD8":
        return None, 0, 0, 0
    i = 2
    while i < len(data):
        while i < len(data) and data[i] != 0xFF:
            i += 1
        while i < len(data) and data[i] == 0xFF:
            i += 1
        if i >= len(data):
            break
        m = data[i]
        i += 1
        if m == 0x00 or m == 0xD8 or m == 0x01 or 0xD0 <= m <= 0xD7:
            continue
        if m in (0xD9, 0xDA) or i + 2 > len(data):
            break
        seg = int.from_bytes(data[i:i + 2], "big")
        if seg < 2 or i + seg > len(data):
            break
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC) and seg >= 8:
            h = int.from_bytes(data[i + 3:i + 5], "big")
            w = int.from_bytes(data[i + 5:i + 7], "big")
            return m, w, h, data[i + 7]
        i += seg
    return None, 0, 0, 0


def check_jpeg(path: str | os.PathLike, max_bytes: int | None = None, max_dimension: int = 12000) -> JpegCheck:
    """Validate a JPEG for the ESP32. Never raises for bad files: fills errors/warnings."""
    path = Path(path)
    chk = JpegCheck(path)
    if path.suffix.lower() not in JPEG_EXTENSIONS:
        chk.errors.append(f"'{path.suffix or 'no extension'}' is not a JPG/JPEG file.")
        return chk
    try:
        data = path.read_bytes()
    except OSError as exc:
        chk.errors.append(f"Cannot read the file: {exc}")
        return chk
    chk.size_bytes = len(data)
    if not data:
        chk.errors.append("The file is empty.")
        return chk
    if data[:3] != b"\xFF\xD8\xFF":
        chk.errors.append("The file content is not JPEG (wrong signature), even though it is named .jpg.")
        return chk
    try:
        with Image.open(io.BytesIO(data)) as im:
            chk.width, chk.height, chk.mode = im.width, im.height, im.mode
            chk.progressive = bool(im.info.get("progressive") or im.info.get("progression"))
            chk.exif_orientation = int(im.getexif().get(0x0112, 1) or 1)
            im.load()   # full decode: catches truncated / corrupted files
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types
        chk.errors.append(f"The JPEG is corrupted or truncated: {exc}")
        return chk

    sof, _, _, comps = read_sof(data)
    chk.sof = sof
    if sof is None:
        chk.errors.append("No JPEG frame header found.")
        return chk
    if sof not in (0xC0, 0xC2) or chk.mode not in ("L", "RGB") or comps not in (1, 3):
        chk.needs_conversion = True
        chk.warnings.append(f"{chk.jpeg_type} JPEG ({chk.mode}) is not supported by the ESP32 decoder: "
                            "it will be re-encoded as a baseline JPEG before sending.")
    elif sof == 0xC2:
        chk.needs_conversion = True
        chk.warnings.append("Progressive JPEG: the ESP32 decoder can only read a 1/8-size preview of it. "
                            "It will be re-encoded as baseline before sending (recommended).")
    if max(chk.width, chk.height) > max_dimension:
        chk.errors.append(f"{chk.width}x{chk.height} is above the {max_dimension}px limit of the firmware.")
    if max_bytes is not None and chk.size_bytes > max_bytes and not chk.needs_conversion:
        chk.errors.append(f"{chk.size_bytes / 1e6:.2f} MB is above the ESP32 limit of {max_bytes / 1e6:.2f} MB.")
    if chk.exif_orientation != 1:
        chk.warnings.append("The file has an EXIF rotation tag. Like the training script, the ESP32 "
                            "ignores it: the image is processed and shown as stored.")
    return chk


def jpeg_bytes_for_device(chk: JpegCheck, convert: bool, quality: int = 95) -> tuple[bytes, str | None]:
    """Bytes to send. Re-encodes as baseline JPEG when needed and allowed (returns a note)."""
    data = chk.path.read_bytes()
    if not chk.needs_conversion:
        return data, None
    if not convert:
        raise ValueError(chk.warnings[0] if chk.warnings else "This JPEG needs conversion.")
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("L" if im.mode == "L" else "RGB")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, progressive=False, optimize=False)
    return buf.getvalue(), f"Re-encoded {chk.jpeg_type} JPEG as baseline (quality {quality}) for the ESP32."


def load_image(path: str | os.PathLike) -> Image.Image:
    """Original image as RGB, exactly as stored (no EXIF rotation, like training)."""
    with Image.open(path) as im:
        return im.convert("RGB")


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, fg=(255, 255, 255),
           bounds: tuple[int, int] | None = None) -> None:
    """Text on a dark box, shifted so it stays inside 'bounds' (image width, height)."""
    pad = 2
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    if bounds is not None:
        x = max(pad, min(x, bounds[0] - tw - 2 * pad))
        y = max(pad, min(y, bounds[1] - th - 2 * pad))
    box = draw.textbbox((x, y), text, font=font)
    draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), fill=LABEL_BG)
    draw.text((x, y), text, font=font, fill=fg)


def annotate(image: Image.Image, result: P.DetectionResult, *, show_cells: bool = True,
             show_regions: bool = True, show_labels: bool = True, show_heatmap: bool = False,
             show_grid: bool = False, legend: bool = True) -> Image.Image:
    """Draw the ESP32 result on a copy of the original image (aspect ratio preserved).

    With legend=True a legend band is appended below the image (the image itself is unchanged
    in size and proportions)."""
    if (image.width, image.height) != (result.jpeg_width, result.jpeg_height):
        # coordinates are in original JPEG pixels; rescale if a different image is passed
        sx, sy = image.width / result.jpeg_width, image.height / result.jpeg_height
    else:
        sx = sy = 1.0
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    short = min(base.size)
    lw = max(2, round(short / 250))
    font = _font(max(11, round(short / 45)))
    g = result.grid_size

    def cell_box(gx: int, gy: int) -> tuple[float, float, float, float]:
        s = result.input_size
        c = result.cell_size
        return (gx * c * result.jpeg_width / s * sx, gy * c * result.jpeg_height / s * sy,
                (gx + 1) * c * result.jpeg_width / s * sx, (gy + 1) * c * result.jpeg_height / s * sy)

    if show_heatmap and result.grid_q:
        probs = result.litter_probability_grid()
        for gy in range(g):
            for gx in range(g):
                p = max(0.0, min(1.0, probs[gy][gx]))
                if p > 0.05:
                    draw.rectangle(cell_box(gx, gy), fill=(255, 140, 0, int(150 * p)))
    if show_grid:
        for k in range(g + 1):
            x = k * base.width / g
            y = k * base.height / g
            draw.line((x, 0, x, base.height), fill=(255, 255, 255, 60), width=1)
            draw.line((0, y, base.width, y), fill=(255, 255, 255, 60), width=1)
    if show_cells:
        for c in result.cells:
            box = (c.x0 * sx, c.y0 * sy, c.x1 * sx, c.y1 * sy)
            draw.rectangle(box, fill=CELL_COLOR + (70,), outline=CELL_COLOR + (255,), width=lw)
    if show_regions:
        for r in result.regions:
            col = region_color(r)
            box = (r.x0 * sx - lw, r.y0 * sy - lw, r.x1 * sx + lw, r.y1 * sy + lw)
            draw.rectangle(box, outline=col + (255,), width=lw + (1 if getattr(r, "material", "") else 0))
            cx, cy = r.centroid_x * sx, r.centroid_y * sy
            rad = 2 * lw
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=col + (255,))
    out = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(out)
    bounds = out.size
    # Material name next to every region (shown even when the numeric labels are hidden).
    if show_regions:
        for r in result.regions:
            if getattr(r, "material", ""):
                _label(draw, (int(r.x0 * sx), int(r.y1 * sy) + lw + 2), f"{r.material} {r.max_p:.2f}", font,
                       fg=region_color(r), bounds=bounds)
    if show_labels:
        if show_cells:
            for c in result.cells:
                _label(draw, (int(c.x0 * sx) + lw + 1, int(c.y0 * sy) + lw + 1), f"{c.p_litter:.2f}", font,
                       bounds=bounds)
        if show_regions:
            for i, r in enumerate(result.regions, 1):
                _label(draw, (int(r.x0 * sx), int(r.y0 * sy) - getattr(font, "size", 11) - 6),
                       f"~region {i}: {r.n_cells} cell(s), max {r.max_p:.2f}", font, fg=region_color(r),
                       bounds=bounds)
    out = out.convert("RGB")
    if legend:
        out = _with_legend_strip(out, result, font, lw)
    return out


def _with_legend_strip(image: Image.Image, result: P.DetectionResult, font, lw: int) -> Image.Image:
    """Adds the legend in a band BELOW the image, so it never hides a detection."""
    lines = [
        (CELL_COLOR, f"Litter cell: probability >= {result.threshold:.2f} "
                     f"({result.grid_size}x{result.grid_size} grid, 8x8 px of model input)"),
        (REGION_COLOR, "Approximate region: adjacent cells grouped (NOT a model bounding box)"),
        (None, f"{len(result.cells)} cell(s), max p={result.max_litter_prob:.2f}, "
               f"ESP32 inference {result.inference_ms:.1f} ms"),
    ]
    pad = 6
    sq = getattr(font, "size", 11)
    probe = ImageDraw.Draw(image)
    line_h = max(sq, max(probe.textbbox((0, 0), t, font=font)[3] for _, t in lines)) + pad
    strip_h = line_h * len(lines) + pad
    out = Image.new("RGB", (image.width, image.height + strip_h), (24, 24, 24))
    out.paste(image, (0, 0))
    draw = ImageDraw.Draw(out)
    y = image.height + pad
    for color, text in lines:
        tx = pad
        if color:
            fill = tuple(int(0.35 * c + 0.65 * 24) for c in color) if color == CELL_COLOR else None
            draw.rectangle((tx, y, tx + sq, y + sq), outline=color, width=max(1, lw // 2), fill=fill)
            tx += sq + pad
        draw.text((tx, y), text, font=font, fill=(235, 235, 235))
        y += line_h
    return out


def save_image(image: Image.Image, path: str | os.PathLike) -> Path:
    """Save as PNG or JPG according to the extension (PNG if none)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        image.convert("RGB").save(path, "JPEG", quality=95)
    elif ext == ".png":
        image.save(path, "PNG")
    else:
        path = path.with_suffix(".png")
        image.save(path, "PNG")
    return path
