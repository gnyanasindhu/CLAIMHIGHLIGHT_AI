# Trained YOLO Models

This directory contains the trained Ultralytics YOLO checkpoints for vehicle damage detection:

- **`best.pt`** (~18.28 MB): Checkpoint achieving the best validation fitness during training. Used by default for inference.
- **`last.pt`** (~18.28 MB): Final checkpoint saved at the completion of epoch 100.

### Model Details
- **Architecture:** YOLO11s (Ultralytics YOLO11 Small)
- **Dataset:** CarDD (Car Damage Dataset)
- **Classes (6):** `dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, `tire flat`
- **Trained Image Size:** 640x640
- **Batch Size:** 8
- **Epochs:** 100 (Optimizer: AdamW)
