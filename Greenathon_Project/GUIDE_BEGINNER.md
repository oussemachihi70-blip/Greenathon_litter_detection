# 🌊 GREENATHON: Coastal-FoundationSeg, the beginner's guide

You have 3 things:

| File | What it is |
|---|---|
| `Coastal_FoundationSeg.ipynb` | The **notebook** (run it in VS Code on your PC). It trains the AI model and does every step of the grid. |
| `esp32s3_firmware/` | The **program for the ESP32-S3 board**. It runs the model on the board and measures speed for the jury. |
| `GUIDE_BEGINNER.md` | This guide. |

---

## 1. The idea in 30 seconds

- A **drone** takes photos of the beach. We want the computer to **draw the outline** of each piece of litter. That is called **segmentation**.
- We use **YOLO11n-seg**, a very **small** AI model (3 million numbers) so it fits on a tiny board.
- A **huge** AI model called **SAM 2** (from Meta) is very good at drawing outlines, but far too big for the board.
  So we use SAM 2 as a **teacher**: it **improves the training outlines**, and the small model learns from these better outlines.
  This is the "foundation model" contribution the jury wants (P3, 30 points).
- Then we shrink the model to **8-bit numbers (INT8)** and run it on the **ESP32-S3**.

### Two discoveries that make your project stand out
1. **The official test set "cheats".** The images are pieces cut from bigger photos, and the pieces **overlap**.
   I checked: **1,422 of the 1,440 test images** come from photos that are also in training.
   The notebook proves this (section 5) and builds a fair "group split" (section 13).
   Tell the jury this: it shows real scientific rigour (generalization + originality points).
2. **Class imbalance.** One class (class 5) has **8,018** objects, the rarest has **842**, so 9.5× more.
   The notebook balances it (copies images with rare classes, removes some majority-only images, copy-paste augmentation).
   On your data this brings the ratio from **9.5× down to 5.8×**.

---

## 2. Running it on your PC (VS Code), step by step

### What the PC needs
- An **NVIDIA graphics card** (RTX 2060 / 3060 or better, 6 GB+ of video memory is ideal). Without one, training takes days.
- **Python 3.10, 3.11 or 3.12** (from <https://www.python.org>). ⚠️ When installing, tick **"Add Python to PATH"**.
- **VS Code** with the **Python** and **Jupyter** extensions (Extensions panel, the 4 squares on the left).
- About **15 GB of free disk space**.

### Step 1: unzip the project
Unzip `Greenathon_Project.zip` anywhere, for example in `C:\Greenathon_Project`.
The dataset can stay where it is (Downloads, another drive...). You just tell the notebook its path.

### Step 2: install PyTorch with GPU support (once)
Open a terminal (in VS Code: **Terminal → New Terminal**) and run these one by one:
```powershell
python -m pip install --upgrade pip
```
```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
```powershell
python -m pip install jupyter ipykernel
```
Check that the GPU is seen (it must print `True`):
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```
If it prints `False`: update your NVIDIA driver (<https://www.nvidia.com/drivers>), restart the PC and try again.

### Step 3: open the notebook
1. VS Code: **File → Open Folder** → choose the `Greenathon_Project` folder.
2. Click `Coastal_FoundationSeg.ipynb`.
3. Top right: **Select Kernel → Python Environments** → pick the Python you installed PyTorch into.

### Step 4: edit the settings cell (section 1)
- **DATASET**: the full path of your dataset. Either the zip or the unzipped folder works. Examples:
  - `DATASET = r"C:\Users\oussema\Downloads\Tunisian_drone_greenathon.zip"`
  - `DATASET = r"D:\datasets\Tunisian_drone_greenathon"` (the folder that contains `train`, `valid`, `test`)

  Tip: in File Explorer, **Shift + right-click** the file → **Copy as path**, then paste it between the quotes. Keep the `r` in front.
- **CLASS_NAMES**: replace `class_0 … class_6` with the real names. Open the dataset page on Roboflow
  (link in the PDF) and copy the 7 class names **in alphabetical order**.
- **TEAM_NAME**: your team name (the submission file will be `TEAMNAME_predictions.json`).

### Step 5: run the cells one by one
Click a cell and press **Shift + Enter**. Wait until it finishes (the cell shows a ✓ and a number) before running the next.

| Section | What happens | Time (RTX 3060-class GPU, approx.) |
|---|---|---|
| 0–7 | install, unzip, statistics, leak check, balancing, mask pictures | ~10 min |
| 8 | **baseline** training | ~25–45 min |
| 9 | SAM 2 improves the masks | ~15–30 min |
| 10 | 3 more trainings (ablation) | ~1.5–2 h |
| 11 | 2 more seeds for baseline and best model (4 trainings) | ~2–3 h |
| 12 | test predictions, **submission file**, mAP + mIoU | ~5 min |
| 13 | fair "group split" test (2 trainings) | ~1 h |
| 14–15 | ONNX + **ESP32 model** | ~10 min |
| 16–17 | bonus: compare models + **drone mission video** | ~1 h |
| 18 | package everything | 1 min |

⏱️ **Watch the first epoch time** in section 8. If one epoch takes more than 2 minutes, set `EPOCHS = 15` in section 1.

### Common problems on PC
| Problem | Fix |
|---|---|
| `Nothing found at: ...` | The DATASET path is wrong. Copy it again with "Copy as path". |
| `NO GPU found by PyTorch` | Redo Step 2, then in VS Code click **Restart** (top of the notebook). |
| `CUDA out of memory` | In section 1 set `BATCH = 8` (or 4), restart the kernel, run again from the top. |
| Training stays stuck at the start | In section 1 set `WORKERS = 0`. |
| Section 15 (esp-ppq) fails to install | Try it in a fresh Python environment, or run only that section on Google Colab. |

### If you stop or the PC restarts
No panic. Results are saved in **`greenathon_results`** (next to the notebook). Run all cells again from the top:
finished trainings print `✅ already done, skipping` and are **not** redone.

### Short on time? Minimum path
Run sections **0 → 12**, then **14 → 15**, then **18**. With `SEEDS = [0]` it's about 2–3 hours.
You lose the seed points (4) but keep everything else. Then come back for 11, 13, 16 and 17 if time remains.

### What you get in `greenathon_results`
- `TEAMNAME_predictions.json` → **the file to submit** (max 5 submissions, the last one counts)
- `results.csv`, `ablation_table.csv`, `seeds_summary.csv` → tables for the report
- `balancing.png`, `mask_quality.png`, `sam_vs_human.png`, `test_predictions.png`, `pareto.png` → pictures for the report/slides
- `final_model.pt`, `final_model.onnx` → required deliverables
- `esp32_model_files.zip` → for the board
- `drone_mission.mp4`, `litter_map.jpg` → bonus + great for the pitch demo
- `params.json`, `versions.txt` → reproducibility points
- Section 18 also creates **`TEAMNAME_deliverables.zip`** next to the notebook with all of this.

The folder `greenathon_work` holds temporary files. You can delete it after the hackathon.

⚠️ **Ask the organizers** how they number `image_id` and `category_id` in the COCO JSON. The notebook uses:
image_id = position of the image in the sorted test folder (from 1), category_id = class + 1 (`CAT_OFFSET` in section 12).

---

## 3. ESP32-S3 N16R8, step by step

**N16R8** means **16 MB flash** (storage) and **8 MB PSRAM** (extra RAM). That's enough to hold the model (~3 MB).

### ⚠️ Be honest with yourself about speed
An ESP32-S3 is a **microcontroller** (240 MHz, no GPU). Segmentation at **640×640** is very heavy for it.
**Expect several seconds per image**: around **0.1–0.3 FPS**.
In the jury's microcontroller category that probably gives **level 4 FPS (1 pt)** and **latency > 1000 ms (1 pt)**.
But you still get the **export (3)**, **runs on board (3)**, **RAM/size (3)**, **energy (5)**, **temperature (2)**,
**complexity (2)** and **quantization (2)** points, because the firmware prints all of them.
💡 If someone on your team has an **Android phone or a Raspberry Pi**, the "single-board/smartphone" category would score better. Keep the ESP32 as your main board if that's what you have.

### Step 1: install the tools (once, ~30 min)
1. Install **VS Code**: <https://code.visualstudio.com>.
2. In VS Code: Extensions (the 4 squares on the left) → search **"ESP-IDF"** (by Espressif) → **Install**.
3. Press **F1** → type **"ESP-IDF: Configure ESP-IDF Extension"** → **Express** → choose version **v5.4** (or newer v5.x) → **Install**. Wait (it downloads a lot).

### Step 2: put the model in the project
1. Take **`esp32_model_files.zip`** from the `greenathon_results` folder.
2. Unzip it into **`esp32s3_firmware/model/`**. You must see:
   - `model/coastal_seg.espdl` (the INT8 model)
   - `model/test_image.rgb` (a test image)
   - `model/class_names.h` (replace the old one when asked)

### Step 3: build and flash
1. VS Code: **File → Open Folder** → choose `esp32s3_firmware`.
2. Plug the board in with a **USB data cable** (on boards with 2 USB ports, use the one marked **COM/UART**).
3. Bottom blue bar of VS Code:
   - click the **chip icon** → choose **esp32s3**
   - click the **plug icon** → choose your COM port (e.g. `COM5`)
   - click the **🔥 flame icon** = *Build, Flash and Monitor*.
   First build: ~5–10 minutes (it downloads ESP-DL automatically).

Or with the terminal (**F1 → "ESP-IDF: Open ESP-IDF Terminal"**). Replace COM5 with your port:
```powershell
idf.py set-target esp32s3
```
```powershell
idf.py build flash monitor -p COM5
```
(To quit the monitor: **Ctrl + ]**)

### Step 4: read the result
In the monitor you'll see each run's time, then:
- the **list of objects** (class, score, box, mask size)
- an **ASCII picture** of the masks (letters A, B, C… = classes)
- the **BENCHMARK FOR THE JURY** block: model size, latency p50/p95, FPS, RAM, temperature

Compare the objects with the "Expected detections" printed in notebook section 15. They should be close (INT8 is slightly less precise).

### If something goes wrong
| Problem | Fix |
|---|---|
| `coastal_seg.espdl: No such file` | You forgot Step 2: the files must be inside `model/`. |
| Board not found / no COM port | Use a data cable (not charge-only), try the other USB port, hold **BOOT** while plugging in. |
| `output 's0_box' not found` | The model was not made by section 15 of the notebook. Redo that section. |
| Board reboots in a loop with "PSRAM" errors | Your board may not be N16R8. Check the chip markings. In `sdkconfig.defaults` try `CONFIG_SPIRAM_MODE_QUAD=y` instead of OCT, then delete `sdkconfig` and the `build` folder and rebuild. |
| Out of memory | Keep `PARAM_COPY false` in `app_main.cpp`. |
| esp-ppq install/quantization fails | Restart the kernel, run sections 0–3, then set `FINAL` and `FINAL_W` by hand (e.g. `FINAL = "bal_sam"`, `FINAL_W = SAVE_DIR + "/weights/bal_sam_s0.pt"`) and run section 15 again. |

> ℹ️ I wrote and syntax-checked this firmware, but **I could not test it on a real board** (I don't have one). If a build error mentions an ESP-DL function, send me the error text and I'll fix it.

---

## 4. Jury measurement day (Sunday 9h–12h, 15 minutes)

Bring: board, USB cable, laptop with the project already **built and flashed**, and a **USB power meter**
(a small USB tester between the cable and the board, ~10 DT).

1. Plug **USB power meter → board**. Open the monitor (`idf.py monitor -p COM5`). Press the board's **RESET** button.
2. While it runs, read the **watts (W)** on the power meter.
3. Fill the table:

| Measure | Where to find it |
|---|---|
| FPS | firmware "FPS" line |
| Latency p50 / p95 | firmware lines |
| RAM | "PSRAM used" + "Internal RAM used" |
| Model size | "Model size" |
| Power (W) | the USB power meter |
| Energy per image (J) | W × (seconds per image), the firmware prints the formula |
| FPS/W | FPS ÷ W |
| Temperature | firmware "start → end" (if it rises a lot and runs get slower = throttling) |
| Params / FLOPs | notebook section 14 (`complexity.json`) |
| Quantization loss | notebook sections 14 (FP32 vs FP16) and 15 (esp-ppq error report) |

---

## 5. Report (10 pages) and pitch (5 min)

**Report plan:**
1. Problem + dataset (stats table, balancing chart before/after)
2. **The leak discovery** (section 5 numbers) and the group split
3. Baseline (YOLO11n-seg: why? smallest seg model, fits a microcontroller)
4. Contribution: SAM 2 teacher refines masks (IoU histogram, before/after picture) + drone-aware balancing (top-down view → vertical flips, copy-paste for small rare objects)
5. Ablation table + seeds (mean ± std)
6. Test results (mask mAP50-95, mIoU, per-class IoU) + group-split results
7. Embedded: ESP-DL INT8, benchmark table, energy
8. Bonus: multi-architecture Pareto + drone mission video
9. Limits (ESP32 speed, rough labels, leak in official split) and future work

**Pitch (5 min):**
- 30 s: the problem (litter on Tunisian beaches, drones can map it)
- 1 min: the leak discovery: "the official test is 99% leaked, we measured the real performance"
- 1.5 min: SAM 2 teacher → tiny student, ablation numbers
- 1 min: **live demo**: the ESP32 printing detections + the drone mission video
- 1 min: benchmark table and conclusion

Good luck! 🍀
