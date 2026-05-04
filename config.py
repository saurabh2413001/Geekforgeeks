# config.py — All hyperparameters and paths in one place

import os

# ── Paths ──────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
TRAIN_RGB_DIR  = os.path.join(BASE_DIR, "data", "train", "rgb", "Color_Images")
TRAIN_SEG_DIR  = os.path.join(BASE_DIR, "data", "train", "seg", "Segmentation")
VAL_RGB_DIR    = os.path.join(BASE_DIR, "data", "val",   "rgb", "Color_Images")
VAL_SEG_DIR    = os.path.join(BASE_DIR, "data", "val",   "seg", "Segmentation")
TEST_IMG_DIR   = os.path.join(BASE_DIR, "testImages")
RUNS_DIR       = os.path.join(BASE_DIR, "runs")

# ── Class Mapping (raw pixel value → 0-based index) ────
# Raw IDs from the problem statement
CLASS_MAP = {
    0:     0,   # background / unlabeled → index 0
    100:   1,   # Trees
    200:   2,   # Lush Bushes
    300:   3,   # Dry Grass
    500:   4,   # Dry Bushes
    550:   5,   # Ground Clutter
    600:   6,   # Flowers
    700:   7,   # Logs
    800:   8,   # Rocks
    7100:  9,   # Landscape
    10000: 10,  # Sky
}

CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass",
    "Dry Bushes", "Ground Clutter", "Flowers",
    "Logs", "Rocks", "Landscape", "Sky"
]

NUM_CLASSES = len(CLASS_NAMES)   # 11

# ── Training Hyperparameters ────────────────────────────
IMAGE_SIZE    = (128, 128)
BATCH_SIZE    = 4
NUM_EPOCHS    = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-4
# DeepLabV3+ backbone
BACKBONE     = "resnet50"

# Checkpoint
BEST_MODEL_PATH = os.path.join(RUNS_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(RUNS_DIR, "last_model.pth")