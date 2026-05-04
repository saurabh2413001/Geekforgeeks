# dataset.py — Custom PyTorch Dataset for Duality segmentation data

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import random

from config import CLASS_MAP, IMAGE_SIZE


def encode_mask(mask_pil):
    """Convert a raw segmentation mask (PIL) with class IDs like 100,200,…
       into a 0-based index mask (numpy uint8)."""
    mask_np = np.array(mask_pil)          # H x W, values are raw class IDs

    # If mask is RGB, convert to single-channel using red channel
    if mask_np.ndim == 3:
        mask_np = mask_np[:, :, 0]

    encoded = np.zeros_like(mask_np, dtype=np.uint8)
    for raw_id, idx in CLASS_MAP.items():
        encoded[mask_np == raw_id] = idx
    return encoded


class DesertSegDataset(Dataset):
    def __init__(self, rgb_dir, seg_dir, augment=False):
        self.rgb_dir  = rgb_dir
        self.seg_dir  = seg_dir
        self.augment  = augment
        self.size     = IMAGE_SIZE

        # Collect matching pairs
        rgb_files = sorted([
            f for f in os.listdir(rgb_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.samples = []
        for f in rgb_files:
            seg_path = os.path.join(seg_dir, f)
            # Try common extensions if exact name not found
            if not os.path.exists(seg_path):
                base = os.path.splitext(f)[0]
                for ext in ['.png', '.jpg', '.jpeg']:
                    alt = os.path.join(seg_dir, base + ext)
                    if os.path.exists(alt):
                        seg_path = alt
                        break
            if os.path.exists(seg_path):
                self.samples.append((os.path.join(rgb_dir, f), seg_path))

        print(f"  Dataset loaded: {len(self.samples)} pairs from {rgb_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, seg_path = self.samples[idx]

        image = Image.open(rgb_path).convert("RGB")
        mask  = Image.open(seg_path)

        # Resize
        image = image.resize(self.size, Image.BILINEAR)
        mask  = mask.resize(self.size,  Image.NEAREST)

        # Augmentation (only for training)
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)
            # Random vertical flip
            if random.random() > 0.3:
                image = TF.vflip(image)
                mask  = TF.vflip(mask)
            # Color jitter
            image = TF.adjust_brightness(image, 0.8 + random.random() * 0.4)
            image = TF.adjust_contrast(image,   0.8 + random.random() * 0.4)
            image = TF.adjust_saturation(image, 0.8 + random.random() * 0.4)

        # Encode mask to 0-based indices
        mask_np = encode_mask(mask)

        # To tensor
        image_tensor = TF.to_tensor(image)                         # [3,H,W] float32 in [0,1]
        image_tensor = TF.normalize(image_tensor,
                                    mean=[0.485, 0.456, 0.406],
                                    std =[0.229, 0.224, 0.225])
        mask_tensor  = torch.from_numpy(mask_np).long()            # [H,W]  int64

        return image_tensor, mask_tensor