# visualize.py — Visualize any segmentation mask with high-contrast colors

import sys
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import CLASS_NAMES

PALETTE = [
    [0,   0,   0],
    [34, 139,  34],
    [0,  200,  80],
    [210, 180, 140],
    [139,  90,  43],
    [128, 128, 128],
    [255, 215,   0],
    [101,  67,  33],
    [169, 169, 169],
    [222, 184, 135],
    [135, 206, 235],
]


def visualize(rgb_path, seg_path=None):
    rgb = Image.open(rgb_path).convert("RGB")

    if seg_path:
        from dataset import encode_mask
        mask     = Image.open(seg_path)
        mask_np  = encode_mask(mask)
        h, w     = mask_np.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        for idx, color in enumerate(PALETTE):
            color_mask[mask_np == idx] = color

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(rgb);           axes[0].set_title("RGB Image"); axes[0].axis('off')
        axes[1].imshow(color_mask);    axes[1].set_title("Segmentation Mask"); axes[1].axis('off')

        # Legend
        patches = [mpatches.Patch(color=[c/255 for c in PALETTE[i]],
                                  label=CLASS_NAMES[i])
                   for i in range(len(CLASS_NAMES))]
        fig.legend(handles=patches, loc='lower center', ncol=4,
                   fontsize=8, bbox_to_anchor=(0.5, -0.05))
        plt.tight_layout()
    else:
        plt.figure(figsize=(7, 6))
        plt.imshow(rgb)
        plt.title("RGB Image")
        plt.axis('off')
        plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    # Usage: python visualize.py <rgb_path> [seg_path]
    if len(sys.argv) < 2:
        print("Usage: python visualize.py <rgb_image_path> [seg_mask_path]")
        sys.exit(1)
    rgb_p = sys.argv[1]
    seg_p = sys.argv[2] if len(sys.argv) > 2 else None
    visualize(rgb_p, seg_p)