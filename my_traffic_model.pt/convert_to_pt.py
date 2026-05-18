"""
convert_to_pt.py
================
Converts the extracted YOLOv8 folder checkpoint back into a standard .pt file.

Usage:
    Update the paths below then run: python convert_to_pt.py
"""

import torch
import zipfile
import os
import shutil

# ======================================================================
# CONFIG
# ======================================================================
BEST_FOLDER = r"F:\traffic images\my_traffic_model.pt\best"
OUTPUT_PT   = r"F:\traffic images\best.pt"
# ======================================================================

# Step 1: Rezip the folder into a proper .pt (which is just a zip file)
temp_zip = OUTPUT_PT + ".tmp.zip"
print(f"Repacking folder into zip: {temp_zip}")

with zipfile.ZipFile(temp_zip, "w", zipfile.ZIP_STORED) as zf:
    for root, dirs, files in os.walk(BEST_FOLDER):
        for file in files:
            full_path  = os.path.join(root, file)
            arcname    = os.path.relpath(full_path, os.path.dirname(BEST_FOLDER))
            zf.write(full_path, arcname)
            print(f"  + {arcname}")

# Step 2: Rename to .pt
if os.path.exists(OUTPUT_PT):
    os.remove(OUTPUT_PT)
os.rename(temp_zip, OUTPUT_PT)
print(f"\nSaved as: {OUTPUT_PT}")

# Step 3: Verify it loads correctly
print("\nVerifying...")
ckpt = torch.load(OUTPUT_PT, map_location="cpu", weights_only=False)
print(f"Type         : {type(ckpt)}")
if isinstance(ckpt, dict):
    print(f"Keys         : {list(ckpt.keys())}")
    if "epoch"        in ckpt: print(f"Epoch        : {ckpt['epoch']}")
    if "best_fitness" in ckpt: print(f"Best fitness : {ckpt['best_fitness']}")
    if "version"      in ckpt: print(f"Version      : {ckpt['version']}")

size_mb = os.path.getsize(OUTPUT_PT) / 1024 / 1024
print(f"\nDone!  {OUTPUT_PT}  ({size_mb:.1f} MB)")
print(f"\nUse in your pipeline:")
print(f"  infer_bf16.py / infer_raw.py  → WEIGHTS      = r'{OUTPUT_PT}'")
print(f"  save_int4.py                  → BF16_WEIGHTS = r'{OUTPUT_PT}'")