"""
Stage 1: Image → Prediction
==============================
Loads DermaMNIST, builds a pretrained ResNet-18, trains it on 7-class
skin lesion classification, and evaluates on the test set.

Pipeline:
  1. Download and explore DermaMNIST dataset
  2. Set up transforms and DataLoaders
  3. Fine-tune ResNet-18 (pretrained on ImageNet)
  4. Evaluate on test set with per-class metrics
  5. Save best checkpoint and plots

Outputs:
  - checkpoints/best_model.pt
  - outputs/plots/sample_grid.png
  - outputs/plots/class_distribution.png
  - outputs/plots/training_curves.png
  - outputs/plots/confusion_matrix.png

Usage:
  python src/stage1_prediction.py              (full pipeline: explore + train + evaluate)
  python src/stage1_prediction.py --skip-train (evaluate existing checkpoint only)
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from medmnist import DermaMNIST

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOT_DIR = os.path.join(PROJECT_ROOT, "outputs", "plots")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

NUM_CLASSES = 7
BATCH_SIZE = 32
IMAGE_SIZE = 224
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
PATIENCE = 5

CLASS_NAMES = [
    "Actinic keratoses",       # 0
    "Basal cell carcinoma",    # 1
    "Benign keratosis-like",   # 2
    "Dermatofibroma",          # 3
    "Melanoma",                # 4
    "Melanocytic nevi",        # 5
    "Vascular lesions",        # 6
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ══════════════════════════════════════════════
# DATA LOADING & EXPLORATION
# ══════════════════════════════════════════════

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def get_dataloaders(batch_size=BATCH_SIZE):
    """Return train, val, test DataLoaders with proper transforms."""
    os.makedirs(DATA_DIR, exist_ok=True)

    train_dataset = DermaMNIST(split="train", download=True, root=DATA_DIR,
                               transform=train_transform, size=IMAGE_SIZE)
    val_dataset   = DermaMNIST(split="val",   download=True, root=DATA_DIR,
                               transform=eval_transform, size=IMAGE_SIZE)
    test_dataset  = DermaMNIST(split="test",  download=True, root=DATA_DIR,
                               transform=eval_transform, size=IMAGE_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader


def explore_dataset():
    """Download raw dataset, print stats, and generate exploration plots."""
    print("=" * 60)
    print("STAGE 1: IMAGE → PREDICTION")
    print("=" * 60)
    print("\n[1/4] Exploring dataset...\n")

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    train_ds = DermaMNIST(split="train", download=True, root=DATA_DIR, size=IMAGE_SIZE)
    val_ds   = DermaMNIST(split="val",   download=True, root=DATA_DIR, size=IMAGE_SIZE)
    test_ds  = DermaMNIST(split="test",  download=True, root=DATA_DIR, size=IMAGE_SIZE)

    # Print summary
    for name, ds in [("Train", train_ds), ("Val", val_ds), ("Test", test_ds)]:
        img, label = ds[0]
        img_array = np.array(img)
        print(f"  {name}: {len(ds)} samples | shape: {img_array.shape} | "
              f"pixels: [{img_array.min()}, {img_array.max()}]")

    print(f"  Total: {len(train_ds) + len(val_ds) + len(test_ds)} images across {NUM_CLASSES} classes")

    # Class distribution
    splits = {"Train": train_ds, "Val": val_ds, "Test": test_ds}
    counts = {}
    for split_name, ds in splits.items():
        labels = np.array([ds[i][1].squeeze() for i in range(len(ds))])
        counts[split_name] = [np.sum(labels == c) for c in range(NUM_CLASSES)]

    print(f"\n  {'Class':<28} {'Train':>6} {'Val':>6} {'Test':>6}")
    print("  " + "-" * 50)
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:<28} {counts['Train'][i]:>6} {counts['Val'][i]:>6} {counts['Test'][i]:>6}")

    # Plot class distribution
    x = np.arange(NUM_CLASSES)
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, counts["Train"], width, label="Train", color="#4C72B0")
    ax.bar(x,         counts["Val"],   width, label="Val",   color="#55A868")
    ax.bar(x + width, counts["Test"],  width, label="Test",  color="#C44E52")
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.set_title("DermaMNIST Class Distribution", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    # Plot sample grid
    samples_per_class = 4
    class_indices = {c: [] for c in range(NUM_CLASSES)}
    for i in range(len(train_ds)):
        _, label = train_ds[i]
        c = int(label.squeeze())
        if len(class_indices[c]) < samples_per_class:
            class_indices[c].append(i)
        if all(len(v) >= samples_per_class for v in class_indices.values()):
            break

    fig, axes = plt.subplots(NUM_CLASSES, samples_per_class,
                             figsize=(3 * samples_per_class, 3 * NUM_CLASSES))
    for row, class_idx in enumerate(range(NUM_CLASSES)):
        for col, sample_idx in enumerate(class_indices[class_idx]):
            img, _ = train_ds[sample_idx]
            axes[row, col].imshow(np.array(img))
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_title(CLASS_NAMES[class_idx], fontsize=11,
                                         fontweight="bold", loc="left")
    plt.suptitle("DermaMNIST — Sample Images per Class", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "sample_grid.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Saved plots → {PLOT_DIR}/")


# ══════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════

def build_model(num_classes=NUM_CLASSES):
    """Load pretrained ResNet-18 and replace the final FC layer (512 → 7)."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


def load_trained_model(device):
    """Load the best checkpoint. Returns model in eval mode."""
    model = build_model()
    checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    if not os.path.exists(checkpoint_path):
        print(f"  ERROR: No checkpoint at {checkpoint_path}")
        print("  Run training first (without --skip-train).")
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"  Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(val acc: {checkpoint['val_acc']:.1%})")
    return model


# ══════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch. Returns average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        labels = labels.squeeze().long()
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    """Evaluate on validation set. Returns average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            labels = labels.squeeze().long()
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def train_model(model, train_loader, val_loader, device):
    """Full training loop with early stopping and checkpoint saving."""
    print(f"\n[2/4] Training ResNet-18...")
    print(f"  Epochs: {NUM_EPOCHS} | LR: {LEARNING_RATE} | Patience: {PATIENCE} | Device: {device}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    patience_counter = 0
    best_epoch = 0

    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:>2}/{NUM_EPOCHS}  |  "
              f"Train: {train_loss:.4f} / {train_acc:.1%}  |  "
              f"Val: {val_loss:.4f} / {val_acc:.1%}", end="")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, os.path.join(CHECKPOINT_DIR, "best_model.pt"))
            print("  ← best", end="")
        else:
            patience_counter += 1

        print()

        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    elapsed = time.time() - start_time
    print(f"\n  Training complete in {elapsed:.0f}s")
    print(f"  Best val accuracy: {best_val_acc:.1%} at epoch {best_epoch}")

    # Plot training curves
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   "r-o", markersize=4, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", markersize=4, label="Train Acc")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]],   "r-o", markersize=4, label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "training_curves.png"), dpi=150)
    plt.close()

    return history


# ══════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════

def evaluate_model(model, test_loader, device):
    """Run inference on test set, print metrics, and plot confusion matrix."""
    print(f"\n[3/4] Evaluating on test set...")

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in test_loader:
            labels = labels.squeeze().long()
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    overall_acc = accuracy_score(y_true, y_pred)
    print(f"\n  Overall Accuracy: {overall_acc:.1%} ({np.sum(y_true == y_pred)}/{len(y_true)})")
    print(f"\n  Per-Class Metrics:")
    print("-" * 60)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax1)
    ax1.set_xlabel("Predicted", fontsize=12)
    ax1.set_ylabel("True Label", fontsize=12)
    ax1.set_title("Confusion Matrix (Counts)", fontsize=13)
    ax1.tick_params(axis='x', rotation=35)

    sns.heatmap(cm_normalized, annot=True, fmt=".1%", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax2)
    ax2.set_xlabel("Predicted", fontsize=12)
    ax2.set_ylabel("True Label", fontsize=12)
    ax2.set_title("Confusion Matrix (Normalized)", fontsize=13)
    ax2.tick_params(axis='x', rotation=35)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Top misclassifications
    print("\n  Most Common Misclassifications:")
    cm_copy = cm.copy()
    np.fill_diagonal(cm_copy, 0)
    for _ in range(5):
        idx = np.unravel_index(cm_copy.argmax(), cm_copy.shape)
        if cm_copy[idx] == 0:
            break
        print(f"    {CLASS_NAMES[idx[0]]} → {CLASS_NAMES[idx[1]]}: {cm_copy[idx]} times")
        cm_copy[idx] = 0

    return overall_acc


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Stage 1: Image → Prediction")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, evaluate existing checkpoint only")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")

    # [1/4] Explore dataset
    explore_dataset()

    # [2/4] Train (or skip)
    if not args.skip_train:
        model = build_model()
        train_loader, val_loader, test_loader = get_dataloaders()
        train_model(model, train_loader, val_loader, device)

    # [3/4] Evaluate
    model = load_trained_model(device)
    _, _, test_loader = get_dataloaders()
    overall_acc = evaluate_model(model, test_loader, device)

    # [4/4] Done
    print(f"\n{'=' * 60}")
    print(f"✓ Stage 1 complete. Model accuracy: {overall_acc:.1%}")
    print(f"  Checkpoint: checkpoints/best_model.pt")
    print(f"  Plots: outputs/plots/")
    print(f"  Next: python src/stage2_gradcam.py")
