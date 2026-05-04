# Duality AI Offroad Segmentation — GeeksForGeeks Team

## Model
DeepLabV3+ with ResNet-50 backbone (pretrained on COCO, fine-tuned on desert synthetic data)

## Folder Structure
geeksforgeeks/
├── ENV_SETUP/setup_env.bat   ← Run this first
├── data/train/{rgb,seg}/     ← Put training images here
├── data/val/{rgb,seg}/       ← Put validation images here
├── testImages/               ← Unseen test images go here
├── runs/                     ← Auto-created: checkpoints + graphs
├── config.py                 ← All settings
├── dataset.py                ← Data loading + augmentation
├── model.py                  ← DeepLabV3+ model
├── utils.py                  ← IoU metric + logger
├── train.py                  ← Training script
├── test.py                   ← Testing / inference script
└── visualize.py              ← Visualize any mask

## Setup
```bat
cd ENV_SETUP
setup_env.bat
conda activate EDU
cd ..
```

## Train
```bat
python train.py
```

## Test
```bat
python test.py
```

## Visualize a mask
```bat
python visualize.py data/train/rgb/image001.png data/train/seg/image001.png
```

## Expected Outputs (in runs/)
- `best_model.pth` — Best checkpoint by IoU
- `last_model.pth` — Latest checkpoint
- `training_log.csv` — Epoch-wise loss & IoU
- `training_graphs.png` — Loss + IoU curves
- `predictions/` — Colored prediction images

