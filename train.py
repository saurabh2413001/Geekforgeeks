# train.py — Main training script

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import (
    TRAIN_RGB_DIR, TRAIN_SEG_DIR, VAL_RGB_DIR, VAL_SEG_DIR,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    BEST_MODEL_PATH, LAST_MODEL_PATH, RUNS_DIR, NUM_CLASSES
)
from dataset import DesertSegDataset
from model   import get_model
from utils   import compute_iou, CSVLogger, print_iou_table

os.makedirs(RUNS_DIR, exist_ok=True)

# ── Device ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*50}")
print(f"  Using device : {device}")
print(f"{'='*50}\n")

# ── Datasets & Loaders ──────────────────────────────────
print("Loading datasets...")
train_dataset = DesertSegDataset(TRAIN_RGB_DIR, TRAIN_SEG_DIR, augment=True)
val_dataset   = DesertSegDataset(VAL_RGB_DIR,   VAL_SEG_DIR,   augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=0, pin_memory=False,
                          drop_last=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0, pin_memory=False,
                          drop_last=True)

# ── Model ───────────────────────────────────────────────
print("Loading DeepLabV3+ (ResNet50) model...")
model = get_model(pretrained=True).to(device)

# ── Loss & Optimizer ────────────────────────────────────
criterion = nn.CrossEntropyLoss(ignore_index=255)
optimizer = torch.optim.AdamW(model.parameters(),
                              lr=LEARNING_RATE,
                              weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

# ── Logger ──────────────────────────────────────────────
logger = CSVLogger(os.path.join(RUNS_DIR, "training_log.csv"))

# ── Training Loop ───────────────────────────────────────
best_iou     = 0.0
train_losses = []
val_losses   = []
iou_scores   = []

print(f"\nStarting training for {NUM_EPOCHS} epochs...\n")

for epoch in range(1, NUM_EPOCHS + 1):

    # ── Train phase ─────────────────────────────────────
    model.train()
    running_loss = 0.0

    for batch_idx, (images, masks) in enumerate(train_loader):
        images = images.to(device)
        masks  = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs['out'], masks)

        # Auxiliary loss (helps training)
        if 'aux' in outputs:
            loss += 0.4 * criterion(outputs['aux'], masks)

        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
            print(f"  Epoch [{epoch}/{NUM_EPOCHS}] "
                  f"Batch [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f}")

    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    scheduler.step()

    # ── Validation phase ─────────────────────────────────
    model.eval()
    val_loss   = 0.0
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks  = masks.to(device)

            outputs = model(images)
            loss    = criterion(outputs['out'], masks)
            val_loss += loss.item()

            preds = outputs['out'].argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(masks.cpu())

    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    mean_iou, iou_list = compute_iou(all_preds, all_labels)
    iou_scores.append(mean_iou)

    print(f"\nEpoch [{epoch}/{NUM_EPOCHS}] Summary:")
    print(f"  Train Loss : {avg_train_loss:.4f}")
    print(f"  Val Loss   : {avg_val_loss:.4f}")
    print(f"  Mean IoU   : {mean_iou:.4f}")

    logger.log(epoch, avg_train_loss, avg_val_loss, mean_iou)

    # Save best model
    if mean_iou > best_iou:
        best_iou = mean_iou
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"  ✅ Best model saved! (IoU: {best_iou:.4f})")

    # Save last checkpoint every epoch
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_iou': best_iou,
    }, LAST_MODEL_PATH)
    print()

# ── Print final IoU table ────────────────────────────────
print("\n=== Final Validation IoU per Class ===")
print_iou_table(iou_list)

# ── Save Loss & IoU graphs ───────────────────────────────
epochs_range = range(1, NUM_EPOCHS + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs_range, train_losses, label='Train Loss', color='blue')
axes[0].plot(epochs_range, val_losses,   label='Val Loss',   color='red')
axes[0].set_title('Training & Validation Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(epochs_range, iou_scores, label='Mean IoU', color='green')
axes[1].set_title('Mean IoU over Epochs')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('IoU')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
graph_path = os.path.join(RUNS_DIR, "training_graphs.png")
plt.savefig(graph_path)
print(f"\nGraphs saved to: {graph_path}")
print(f"\n🏆 Training complete! Best IoU: {best_iou:.4f}")
print(f"   Best model at: {BEST_MODEL_PATH}")