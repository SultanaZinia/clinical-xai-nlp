"""
Stage 2: Prediction → Visual Explanation
==========================================
Generates GradCAM heatmaps for selected test images and converts
them into structured textual descriptions (the bridge to Stage 3).

Pipeline:
  1. Select 5 images per class (mix of correct + misclassified)
  2. Generate GradCAM and GradCAM++ heatmaps
  3. Create side-by-side visualizations
  4. Convert heatmaps to structured text via describe_gradcam()
  5. Build structured reports with clinical context

Outputs:
  - outputs/gradcam/{class_name}/       (per-class visualizations)
  - outputs/gradcam/summary_grid.png    (overview grid)
  - outputs/gradcam/selected_images.json
  - outputs/reports/image_reports.json   (structured reports for LLM)

Usage:
  python src/stage2_gradcam.py
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import torchvision.transforms as transforms
from medmnist import DermaMNIST

# Import from stage1
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_prediction import (
    build_model, CLASS_NAMES, NUM_CLASSES,
    IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE
)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
GRADCAM_DIR = os.path.join(PROJECT_ROOT, "outputs", "gradcam")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "reports")

IMAGES_PER_CLASS = 5  # 5 per class = 35 total


# ──────────────────────────────────────────────
# Clinical context per class
# ──────────────────────────────────────────────

CLINICAL_CONTEXT = {
    "Actinic keratoses": (
        "A rough, scaly patch caused by years of sun exposure. Considered precancerous "
        "— can develop into squamous cell carcinoma if untreated. Commonly found on "
        "sun-exposed areas (face, ears, hands). Treatment is recommended."
    ),
    "Basal cell carcinoma": (
        "The most common form of skin cancer. Usually slow-growing and rarely metastasizes, "
        "but can cause significant local tissue destruction if untreated. Often appears as "
        "a pearly or waxy bump, or a flat flesh-colored lesion."
    ),
    "Benign keratosis-like": (
        "Non-cancerous skin growths including seborrheic keratoses and solar lentigo. "
        "Generally harmless and do not require treatment unless for cosmetic reasons. "
        "Can sometimes be confused with melanoma visually."
    ),
    "Dermatofibroma": (
        "A common, benign skin nodule of unknown cause. Usually firm to the touch, "
        "brownish in color, and found on the legs. Typically painless and does not "
        "require treatment."
    ),
    "Melanoma": (
        "A serious and potentially life-threatening skin cancer arising from melanocytes. "
        "Early detection is critical for prognosis. Evaluated using the ABCDE criteria: "
        "Asymmetry, Border irregularity, Color variation, Diameter >6mm, and Evolution. "
        "Requires immediate clinical attention."
    ),
    "Melanocytic nevi": (
        "Common moles — benign tumors of melanocytes. Usually uniform in color and "
        "symmetric. Monitoring for changes (size, shape, color) is recommended as "
        "some may rarely transform into melanoma."
    ),
    "Vascular lesions": (
        "Lesions related to blood vessels, including angiomas, angiokeratomas, and "
        "pyogenic granulomas. Usually benign. Characterized by red, purple, or blue "
        "coloration due to blood vessel involvement."
    ),
}


# ══════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════

def load_model(device):
    """Load trained model from checkpoint."""
    model = build_model()
    checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    if not os.path.exists(checkpoint_path):
        print(f"  ERROR: No checkpoint at {checkpoint_path}")
        print("  Run stage1_prediction.py first.")
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"  Loaded model from epoch {checkpoint['epoch']} (val acc: {checkpoint['val_acc']:.1%})")
    return model


def preprocess_image(pil_image):
    """Transform a PIL image for model input."""
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform(pil_image)


# ══════════════════════════════════════════════
# IMAGE SELECTION
# ══════════════════════════════════════════════

def select_images(model, dataset, device):
    """
    Select IMAGES_PER_CLASS images per class.
    Prioritize: 3 correctly classified + 2 misclassified per class.
    """
    print("\n[1/4] Selecting images (mix of correct + misclassified)...")

    correct_per_class = {c: [] for c in range(NUM_CLASSES)}
    wrong_per_class = {c: [] for c in range(NUM_CLASSES)}

    for idx in range(len(dataset)):
        pil_img, label = dataset[idx]
        true_class = int(label.squeeze())

        input_tensor = preprocess_image(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            pred_class = probs.argmax(dim=1).item()
            confidence = probs[0, pred_class].item()

        entry = {
            "index": idx,
            "true_class": true_class,
            "pred_class": pred_class,
            "confidence": confidence,
            "is_correct": true_class == pred_class,
            "top3": [
                {"class": int(c), "name": CLASS_NAMES[int(c)], "confidence": float(probs[0, c])}
                for c in probs[0].argsort(descending=True)[:3]
            ],
        }

        if true_class == pred_class:
            correct_per_class[true_class].append(entry)
        else:
            wrong_per_class[true_class].append(entry)

    # Select: prefer 2 misclassified + 3 correct per class
    selected = []
    for c in range(NUM_CLASSES):
        correct = sorted(correct_per_class[c], key=lambda x: x["confidence"], reverse=True)
        wrong = sorted(wrong_per_class[c], key=lambda x: x["confidence"], reverse=True)

        picks = []
        picks.extend(wrong[:2])
        remaining = IMAGES_PER_CLASS - len(picks)
        picks.extend(correct[:remaining])

        if len(picks) < IMAGES_PER_CLASS:
            all_available = correct + wrong
            for entry in all_available:
                if entry not in picks and len(picks) < IMAGES_PER_CLASS:
                    picks.append(entry)

        selected.extend(picks)

        n_correct = sum(1 for p in picks if p["is_correct"])
        n_wrong = sum(1 for p in picks if not p["is_correct"])
        print(f"  {CLASS_NAMES[c]:<28} → {n_correct} correct, {n_wrong} misclassified")

    print(f"\n  Total selected: {len(selected)} images")
    return selected


# ══════════════════════════════════════════════
# GRADCAM GENERATION
# ══════════════════════════════════════════════

def generate_gradcam(model, pil_image, pred_class, device):
    """Generate GradCAM and GradCAM++ heatmaps for a single image."""
    input_tensor = preprocess_image(pil_image).unsqueeze(0).to(device)
    targets = [ClassifierOutputTarget(pred_class)]
    target_layers = [model.layer4[-1]]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        gradcam_heatmap = cam(input_tensor=input_tensor, targets=targets)[0, :]

    with GradCAMPlusPlus(model=model, target_layers=target_layers) as cam_pp:
        gradcampp_heatmap = cam_pp(input_tensor=input_tensor, targets=targets)[0, :]

    return gradcam_heatmap, gradcampp_heatmap


def create_visualization(pil_image, gradcam_heatmap, gradcampp_heatmap, entry, save_path):
    """Create side-by-side figure: [Original] | [GradCAM] | [GradCAM++]."""
    rgb_image = np.array(pil_image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0

    gradcam_overlay = show_cam_on_image(rgb_image, gradcam_heatmap, use_rgb=True)
    gradcampp_overlay = show_cam_on_image(rgb_image, gradcampp_heatmap, use_rgb=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(rgb_image)
    axes[0].set_title("Original", fontsize=13)
    axes[0].axis("off")

    axes[1].imshow(gradcam_overlay)
    axes[1].set_title("GradCAM", fontsize=13)
    axes[1].axis("off")

    axes[2].imshow(gradcampp_overlay)
    axes[2].set_title("GradCAM++", fontsize=13)
    axes[2].axis("off")

    true_name = CLASS_NAMES[entry["true_class"]]
    pred_name = CLASS_NAMES[entry["pred_class"]]
    conf = entry["confidence"]
    status = "CORRECT" if entry["is_correct"] else "WRONG"
    color = "green" if entry["is_correct"] else "red"

    fig.suptitle(
        f"Predicted: {pred_name} ({conf:.1%})  |  True: {true_name}  |  [{status}]",
        fontsize=13, fontweight="bold", color=color, y=0.02
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════
# HEATMAP → TEXT DESCRIPTION
# ══════════════════════════════════════════════

def describe_gradcam(heatmap, threshold=0.5):
    """
    Convert a GradCAM heatmap (2D numpy array, values 0-1) into a
    structured textual description for the LLM.
    """
    h, w = heatmap.shape
    high_activation = heatmap > threshold
    total_pixels = h * w

    if high_activation.sum() == 0:
        return {
            "position": "diffuse",
            "spread": "no concentrated focus",
            "intensity": "weak",
            "area_percentage": "0.0%",
            "location_note": "no specific region",
            "center_of_mass": {"y": 0.5, "x": 0.5},
            "max_activation": round(float(heatmap.max()), 3),
            "summary": "The model shows no concentrated attention on any specific region, "
                       "suggesting low confidence or diffuse feature detection."
        }

    # Center of mass
    ys, xs = np.where(high_activation)
    cy, cx = ys.mean() / h, xs.mean() / w

    # Position (3x3 grid)
    vertical = "upper" if cy < 0.33 else ("middle" if cy < 0.66 else "lower")
    horizontal = "left" if cx < 0.33 else ("center" if cx < 0.66 else "right")
    position = f"{vertical}-{horizontal}"

    # Spread
    area_ratio = high_activation.sum() / total_pixels
    if area_ratio < 0.05:
        spread = "very tightly concentrated"
    elif area_ratio < 0.1:
        spread = "tightly concentrated"
    elif area_ratio < 0.2:
        spread = "moderately focused"
    elif area_ratio < 0.35:
        spread = "broadly focused"
    else:
        spread = "widely distributed"

    # Intensity
    max_val = float(heatmap.max())
    if max_val > 0.9:
        intensity = "very strong"
    elif max_val > 0.7:
        intensity = "strong"
    elif max_val > 0.5:
        intensity = "moderate"
    else:
        intensity = "weak"

    # Location note (center vs edge)
    center_mask = np.zeros((h, w), dtype=bool)
    margin = int(0.2 * h)
    center_mask[margin:h-margin, margin:w-margin] = True

    center_activation = (high_activation & center_mask).sum()
    edge_activation = (high_activation & ~center_mask).sum()

    if center_activation > edge_activation * 2:
        location_note = "centered on the lesion"
    elif edge_activation > center_activation * 2:
        location_note = "focused on the periphery/border of the lesion"
    else:
        location_note = "spanning both the center and border of the lesion"

    area_pct = f"{area_ratio * 100:.1f}%"

    summary = (
        f"The model focused most strongly on the {position} region of the image, "
        f"{location_note}. The attention was {spread} with {intensity} intensity, "
        f"covering approximately {area_pct} of the image area."
    )

    return {
        "position": position,
        "spread": spread,
        "intensity": intensity,
        "area_percentage": area_pct,
        "location_note": location_note,
        "center_of_mass": {"y": round(cy, 3), "x": round(cx, 3)},
        "max_activation": round(max_val, 3),
        "summary": summary,
    }


# ══════════════════════════════════════════════
# STRUCTURED REPORT BUILDER
# ══════════════════════════════════════════════

def build_report(entry, gradcam_description):
    """Combine prediction data, GradCAM description, and clinical context."""
    true_name = CLASS_NAMES[entry["true_class"]]
    pred_name = CLASS_NAMES[entry["pred_class"]]

    return {
        "image_id": f"test_{entry['index']:04d}",
        "true_class": true_name,
        "predicted_class": pred_name,
        "confidence": round(entry["confidence"], 4),
        "is_correct": entry["is_correct"],
        "top_3_predictions": entry["top3"],
        "gradcam_description": gradcam_description,
        "gradcam_focus_region": gradcam_description["position"],
        "gradcam_spread": gradcam_description["spread"],
        "gradcam_intensity": gradcam_description["intensity"],
        "gradcam_area": gradcam_description["area_percentage"],
        "gradcam_summary": gradcam_description["summary"],
        "clinical_context": CLINICAL_CONTEXT[pred_name],
        "true_class_context": CLINICAL_CONTEXT[true_name] if true_name != pred_name else None,
    }


# ══════════════════════════════════════════════
# SUMMARY GRID
# ══════════════════════════════════════════════

def create_summary_grid(dataset, selected, model, device):
    """Overview grid: one row per class, showing correct vs misclassified GradCAM."""
    print("\n[4/4] Creating summary grid...")

    grid_picks = {}
    for entry in selected:
        c = entry["true_class"]
        if c not in grid_picks:
            grid_picks[c] = {"correct": None, "wrong": None}
        if entry["is_correct"] and grid_picks[c]["correct"] is None:
            grid_picks[c]["correct"] = entry
        elif not entry["is_correct"] and grid_picks[c]["wrong"] is None:
            grid_picks[c]["wrong"] = entry

    fig, axes = plt.subplots(NUM_CLASSES, 4, figsize=(20, NUM_CLASSES * 4))

    for row, class_idx in enumerate(range(NUM_CLASSES)):
        picks = grid_picks.get(class_idx, {"correct": None, "wrong": None})

        for col_offset, (label, pick) in enumerate(
            [("Correct", picks["correct"]), ("Misclassified", picks["wrong"])]
        ):
            col_base = col_offset * 2

            if pick is None:
                axes[row, col_base].text(0.5, 0.5, f"No {label.lower()}\nsample",
                                          ha="center", va="center", fontsize=10)
                axes[row, col_base].axis("off")
                axes[row, col_base + 1].axis("off")
                continue

            pil_img, _ = dataset[pick["index"]]
            rgb_image = np.array(pil_img.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0

            gradcam_heatmap, _ = generate_gradcam(model, pil_img, pick["pred_class"], device)
            overlay = show_cam_on_image(rgb_image, gradcam_heatmap, use_rgb=True)

            axes[row, col_base].imshow(rgb_image)
            axes[row, col_base].axis("off")

            axes[row, col_base + 1].imshow(overlay)
            axes[row, col_base + 1].axis("off")

            pred_name = CLASS_NAMES[pick["pred_class"]]
            conf = pick["confidence"]
            color = "green" if pick["is_correct"] else "red"
            axes[row, col_base + 1].set_title(
                f"→ {pred_name} ({conf:.0%})", fontsize=9, color=color
            )

        axes[row, 0].set_ylabel(CLASS_NAMES[class_idx], fontsize=11, fontweight="bold",
                                 rotation=0, labelpad=120, va="center")

    col_titles = ["Correct: Original", "Correct: GradCAM",
                  "Misclassified: Original", "Misclassified: GradCAM"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold", pad=10)

    plt.suptitle("GradCAM Summary — All Classes", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(GRADCAM_DIR, "summary_grid.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved summary grid → outputs/gradcam/summary_grid.png")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 2: PREDICTION → VISUAL EXPLANATION")
    print("=" * 60)

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"  Device: {device}\n")

    # Load model and data
    model = load_model(device)
    os.makedirs(DATA_DIR, exist_ok=True)
    dataset = DermaMNIST(split="test", download=True, root=DATA_DIR, size=IMAGE_SIZE)

    # [1/4] Select images
    selected = select_images(model, dataset, device)

    # [2/4] Generate GradCAM visualizations
    print("\n[2/4] Generating GradCAM visualizations...")
    os.makedirs(GRADCAM_DIR, exist_ok=True)

    for i, entry in enumerate(selected):
        pil_img, _ = dataset[entry["index"]]
        class_name = CLASS_NAMES[entry["true_class"]].lower().replace(" ", "_")

        class_dir = os.path.join(GRADCAM_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)

        gradcam_heatmap, gradcampp_heatmap = generate_gradcam(
            model, pil_img, entry["pred_class"], device
        )

        entry["gradcam_max_intensity"] = float(gradcam_heatmap.max())
        entry["gradcam_mean_intensity"] = float(gradcam_heatmap.mean())

        status = "correct" if entry["is_correct"] else "wrong"
        filename = f"img{entry['index']:04d}_{status}.png"
        save_path = os.path.join(class_dir, filename)

        create_visualization(pil_img, gradcam_heatmap, gradcampp_heatmap, entry, save_path)

        pred_name = CLASS_NAMES[entry["pred_class"]]
        print(f"  [{i+1:>2}/{len(selected)}] {CLASS_NAMES[entry['true_class']]} → {pred_name} "
              f"({entry['confidence']:.0%}) {'✓' if entry['is_correct'] else '✗'}")

    # Save selection metadata
    metadata_path = os.path.join(GRADCAM_DIR, "selected_images.json")
    with open(metadata_path, "w") as f:
        json.dump(selected, f, indent=2)

    # [3/4] Extract structured features and build reports
    print("\n[3/4] Extracting structured features → text descriptions...")
    os.makedirs(REPORTS_DIR, exist_ok=True)

    reports = []
    for i, entry in enumerate(selected):
        pil_img, _ = dataset[entry["index"]]

        # Regenerate heatmap for description
        input_tensor = preprocess_image(pil_img).unsqueeze(0).to(device)
        targets = [ClassifierOutputTarget(entry["pred_class"])]
        target_layers = [model.layer4[-1]]

        with GradCAM(model=model, target_layers=target_layers) as cam:
            heatmap = cam(input_tensor=input_tensor, targets=targets)[0, :]

        description = describe_gradcam(heatmap)
        report = build_report(entry, description)
        reports.append(report)

        status = "✓" if entry["is_correct"] else "✗"
        print(f"  [{i+1:>2}/{len(selected)}] {status} {report['image_id']} | "
              f"Attention: {description['position']}, {description['spread']}")

    reports_path = os.path.join(REPORTS_DIR, "image_reports.json")
    with open(reports_path, "w") as f:
        json.dump(reports, f, indent=2)
    print(f"\n  Saved {len(reports)} structured reports → {reports_path}")

    # [4/4] Summary grid
    create_summary_grid(dataset, selected, model, device)

    # Summary
    correct = sum(1 for r in reports if r["is_correct"])
    wrong = len(reports) - correct
    print(f"\n{'=' * 60}")
    print(f"✓ Stage 2 complete. {len(reports)} images analyzed ({correct} correct, {wrong} misclassified)")
    print(f"  GradCAM visuals: outputs/gradcam/")
    print(f"  Structured reports: outputs/reports/image_reports.json")
    print(f"  Next: python src/stage3_explanation.py")
