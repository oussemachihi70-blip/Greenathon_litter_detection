"""ESP32 AI Litter Detection - Windows desktop application entry point.

    python pc_app/main.py            (or RUN_WINDOWS.bat)

The neural network runs on the ESP32-S3; this program only sends JPG files over USB serial
and displays the detections it receives.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Allow "python pc_app/main.py" as well as "python -m pc_app.main".
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gui import run  # noqa: E402


def setup_logging() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ESP32LitterDetection"
    base.mkdir(parents=True, exist_ok=True)
    log_file = base / "pc_app.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()])
    return log_file


if __name__ == "__main__":
    path = setup_logging()
    logging.getLogger("esp32_litter").info("log file: %s", path)
    sys.exit(run())
