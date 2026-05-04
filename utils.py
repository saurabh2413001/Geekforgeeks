# utils.py — IoU metric, loss, logging helpers

import torch
import numpy as np
import os
import csv
from config import NUM_CLASSES, CLASS_NAMES


# ── IoU Metric ─────────────────────────────────────────

def compute_iou(preds, labels, num_classes=NUM_CLASSES):
    """
    preds  : (N, H, W) int64 predicted class indices
    labels : (N, H, W) int64 ground-truth class indices
    Returns mean IoU (scalar) and per-class IoU list.
    """
    iou_per_class = []
    for cls in range(num_classes):
        pred_cls  = (preds  == cls)
        label_cls = (labels == cls)
        intersection = (pred_cls & label_cls).sum().item()
        union        = (pred_cls | label_cls).sum().item()
        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou_per_class.append(intersection / union)
    valid = [v for v in iou_per_class if not np.isnan(v)]
    mean_iou = np.mean(valid) if valid else 0.0
    return mean_iou, iou_per_class


# ── CSV Logger ──────────────────────────────────────────

class CSVLogger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "mean_iou"])

    def log(self, epoch, train_loss, val_loss, mean_iou):
        with open(self.path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.4f}",
                             f"{val_loss:.4f}", f"{mean_iou:.4f}"])


# ── Print per-class IoU ────────────────────────────────

def print_iou_table(iou_list):
    print(f"\n{'Class':<20} {'IoU':>8}")
    print("-" * 30)
    for name, iou in zip(CLASS_NAMES, iou_list):
        val = f"{iou:.4f}" if not np.isnan(iou) else "  N/A "
        print(f"{name:<20} {val:>8}")
    valid = [v for v in iou_list if not np.isnan(v)]
    print("-" * 30)
    print(f"{'Mean IoU':<20} {np.mean(valid):>8.4f}\n")