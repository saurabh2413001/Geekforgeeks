# test.py — Run inference on unseen testImages and compute IoU if masks exist

import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import (
    TEST_IMG_DIR, RUNS_DIR, BEST_MODEL_PATH,
    IMAGE_SIZE, CLASS_NAMES, NUM_CLASSES, CLASS_MAP
)
from model  import get_model
from utils  import compute_iou, print_iou_table
from dataset import encode_mask

# ── Color palette for visualization ────────────────────
PALETTE = [
    [0,   0,   0],    # 0 Background  - Black
    [34, 139,  34],   # 1 Trees       - Forest Green
    [0,  200,  80],   # 2 Lush Bushes - Lime Green
    [210, 180, 140],  # 3 Dry Grass   - Tan
    [139,  90,  43],  # 4 Dry Bushes  - Brown
    [128, 128, 128],  # 5 Ground Clutter - Gray
    [255, 215,   0],  # 6 Flowers     - Gold
    [101,  67,  33],  # 7 Logs        - Dark Brown
    [169, 169, 169],  # 8 Rocks       - Dark Gray
    [222, 184, 135],  # 9 Landscape   - Burlywood
    [135, 206, 235],  # 10 Sky        - Sky Blue
]


def mask_to_color(mask_np):
    """Convert index mask (H,W) to RGB image."""
    h, w = mask_np.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, color in enumerate(PALETTE):
        color_mask[mask_np == idx] = color
    return color_mask


def preprocess(image_path):
    image = Image.open(image_path).convert("RGB")
    orig  = image.copy()
    image = image.resize(IMAGE_SIZE, Image.BILINEAR)
    tensor = TF.to_tensor(image)
    tensor = TF.normalize(tensor,
                          mean=[0.485, 0.456, 0.406],
                          std =[0.229, 0.224, 0.225])
    return tensor.unsqueeze(0), orig   # (1,3,H,W), PIL original


# ── Setup ───────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")

os.makedirs(os.path.join(RUNS_DIR, "predictions"), exist_ok=True)

# ── Load model ──────────────────────────────────────────
print(f"Loading best model from: {BEST_MODEL_PATH}")
model = get_model(pretrained=False).to(device)
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
model.eval()
print("Model loaded!\n")

# ── Collect test images ─────────────────────────────────
img_files = sorted([
    f for f in os.listdir(TEST_IMG_DIR)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
])
print(f"Found {len(img_files)} test images.\n")

all_preds  = []
all_labels = []

for fname in img_files:
    img_path = os.path.join(TEST_IMG_DIR, fname)
    tensor, orig_img = preprocess(img_path)
    tensor = tensor.to(device)

    with torch.no_grad():
        output = model(tensor)['out']         # (1, C, H, W)
        pred   = output.argmax(dim=1).squeeze().cpu().numpy()  # (H, W)

    # Color prediction
    color_pred = mask_to_color(pred)

    # Check if ground truth mask exists (same name in testImages)
    base   = os.path.splitext(fname)[0]
    gt_path = None
    for ext in ['.png', '.jpg', '.jpeg']:
        candidate = os.path.join(TEST_IMG_DIR, base + "_seg" + ext)
        if os.path.exists(candidate):
            gt_path = candidate
            break

    # Save visualization
    orig_resized = orig_img.resize(IMAGE_SIZE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(orig_resized)
    axes[0].set_title("Input Image")
    axes[0].axis('off')
    axes[1].imshow(color_pred)
    axes[1].set_title("Predicted Segmentation")
    axes[1].axis('off')

    if gt_path:
        gt_mask = Image.open(gt_path).resize(IMAGE_SIZE, Image.NEAREST)
        gt_np   = encode_mask(gt_mask)
        all_preds.append(torch.tensor(pred))
        all_labels.append(torch.tensor(gt_np))
        # Add GT panel
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        axes[0].imshow(orig_resized);    axes[0].set_title("Input");      axes[0].axis('off')
        axes[1].imshow(mask_to_color(gt_np)); axes[1].set_title("Ground Truth"); axes[1].axis('off')
        axes[2].imshow(color_pred);      axes[2].set_title("Prediction"); axes[2].axis('off')

    out_path = os.path.join(RUNS_DIR, "predictions", f"{base}_pred.png")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"  Saved prediction: {out_path}")

# ── IoU if GT available ──────────────────────────────────
if all_preds:
    preds_t  = torch.stack(all_preds)
    labels_t = torch.stack(all_labels)
    mean_iou, iou_list = compute_iou(preds_t, labels_t)
    print("\n=== Test IoU Results ===")
    print_iou_table(iou_list)
else:
    print("\nNo ground-truth masks found — predictions saved for manual review.")

print(f"\n✅ Testing complete! Predictions in: {RUNS_DIR}/predictions/")