"""Train and export the smallest ESP32-S3 litter detector on this PC.

The dataset must already be extracted. This supports Roboflow YOLOv11 datasets
(data.yaml + images/labels), including the dataset named in the project brief.

Example from the project root (Windows, Python 3.11):
    py -3.11 training/run_local.py --dataset "D:/datasets/Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images.v1i.yolov11"

Outputs:
    training/work_esp32/model/model_int8.tflite    - testable int8 model
    firmware_src/                                  - C++ files to flash on ESP32-S3

This launcher extracts the maintained prepare/train/export scripts embedded in
Kaggle_entrainement_dechets_ESP32.ipynb, then runs them locally. Keeping the
training and firmware exporter identical prevents PC-versus-board mismatch.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Kaggle_entrainement_dechets_ESP32.ipynb"
SCRIPT_NAMES = {"common.py", "prepare_data.py", "train.py", "tester_image.py"}


def extract_scripts(destination: Path) -> None:
    """Extract %%writefile Python cells from the supplied notebook."""
    if not NOTEBOOK.is_file():
        raise FileNotFoundError(f"Notebook not found: {NOTEBOOK}")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        text = "".join(source) if isinstance(source, list) else source
        if not text.startswith("%%writefile "):
            continue
        first_line, _, body = text.partition("\n")
        name = Path(first_line.removeprefix("%%writefile ").strip()).name
        if name in SCRIPT_NAMES:
            (destination / name).write_text(body, encoding="utf-8")
            written.add(name)
    missing = SCRIPT_NAMES - written
    if missing:
        raise RuntimeError(f"Could not extract notebook scripts: {sorted(missing)}")


def run(command: list[str]) -> None:
    print("\n+", " ".join(f'"{part}"' if " " in part else part for part in command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path, help="extracted YOLOv11/COCO dataset directory")
    parser.add_argument("--epochs", type=int, default=35, help="35 is a compact, practical default")
    parser.add_argument("--img-size", type=int, choices=(96, 128, 160), default=96,
                        help="96 is lightest; use 128 only if small objects are missed")
    parser.add_argument("--multiclass", action="store_true",
                        help="detect individual litter categories instead of one robust 'litter' class")
    parser.add_argument("--max-images", type=int, default=0, help="limit images for a quick dry run")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="train from scratch if this PC has no Internet access")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    if not dataset.is_dir():
        parser.error(f"Dataset directory does not exist: {dataset}. Extract the .zip/.rar first.")

    scripts = ROOT / "training" / "_generated_scripts"
    work = ROOT / "training" / "work_esp32"
    firmware = ROOT / "firmware_src"
    extract_scripts(scripts)

    # Binary FOMO is the smallest and most reliable option for ESP32 demos.
    prepare = [sys.executable, str(scripts / "prepare_data.py"), "--src", str(dataset), "--out", str(work),
               "--format", "yolo", "--img-size", str(args.img_size), "--max-classes", "1"]
    if not args.multiclass:
        prepare.append("--binary")
    if args.max_images:
        prepare += ["--max-images", str(args.max_images)]
    run(prepare)

    train = [sys.executable, str(scripts / "train.py"), "--data", str(work), "--firmware", str(firmware),
             "--epochs", str(args.epochs), "--alpha", "0.35", "--arena-kb", "3072"]
    if args.no_pretrained:
        train.append("--no-pretrained")
    run(train)

    print("\nDone.")
    print(f"Model:    {work / 'model' / 'model_int8.tflite'}")
    print(f"Report:   {work / 'model' / 'report.md'}")
    print(f"Firmware: {firmware}")


if __name__ == "__main__":
    main()
