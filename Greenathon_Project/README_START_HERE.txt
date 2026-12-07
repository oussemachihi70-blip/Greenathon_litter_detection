GREENATHON - Coastal-FoundationSeg (runs locally on your PC)
=============================================================
1. Read GUIDE_BEGINNER.md, section 2 ("Running it on your PC").
2. Install PyTorch with GPU support (NVIDIA card needed), in a terminal:
     python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
     python -m pip install jupyter ipykernel
3. Open this folder in VS Code, open Coastal_FoundationSeg.ipynb, pick your Python kernel.
4. In section 1 of the notebook set DATASET to the path of your dataset
   (the .zip file OR the unzipped folder), and type the 7 real class names.
5. Run the cells top to bottom with Shift+Enter.
   Results go to the "greenathon_results" folder next to the notebook.
6. ESP32-S3: follow section 3 of the guide (folder esp32s3_firmware).
