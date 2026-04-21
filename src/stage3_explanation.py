"""
Stage 3: Visual Explanation → Words
Usage:
  python src/stage3_explanation.py
  python src/stage3_explanation.py --model llama3.1
  python src/stage3_explanation.py --skip-cards
"""

import os
import sys
import json
import time
import argparse
import requests
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from textwrap import wrap

from medmnist import DermaMNIST

# Import from stage1
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_prediction import CLASS_NAMES, IMAGE_SIZE

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "reports")
GRADCAM_DIR = os.path.join(PROJECT_ROOT, "outputs", "gradcam")
EXPLANATIONS_DIR = os.path.join(PROJECT_ROOT, "outputs", "explanations")
CARDS_DIR = os.path.join(EXPLANATIONS_DIR, "cards")

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1"


# ══════════════════════════════════════════════
# PROMPT ENGINEERING
# ══════════════════════════════════════════════

def build_explanation_prompt(report):
    """
    Build a clinical explanation prompt from a structured report.
    This is the core prompt engineering — what the LLM sees.
    """
    top3 = report["top_3_predictions"]
    runner_up = top3[1] if len(top3) > 1 else {"name": "N/A", "confidence": 0}
    runner_up_name = runner_up.get("name", runner_up.get("class", "N/A"))
    runner_up_conf = runner_up.get("confidence", 0)

    prompt = f"""You are a clinical AI assistant helping a dermatologist understand an AI model's prediction on a skin lesion image.

Based on the following model output, generate a clear, concise clinical explanation (150-200 words) that a clinician can use to evaluate the AI's prediction.

The explanation should:
1. State what the model predicted and its confidence level
2. Describe where on the image the model focused its attention (based on GradCAM)
3. Explain whether the attention pattern is clinically reasonable for this diagnosis
4. Flag any concerns (low confidence, unusual attention patterns, important differential diagnoses)
5. Provide a brief clinical recommendation

Use professional medical language but remain accessible. Do NOT use bullet points — write in flowing prose paragraphs.

MODEL OUTPUT:
- Predicted diagnosis: {report['predicted_class']}
- Confidence: {report['confidence']:.1%}
- Runner-up diagnosis: {runner_up_name} ({runner_up_conf:.1%})
- Model attention (GradCAM): {report['gradcam_summary']}
- Attention intensity: {report['gradcam_intensity']}
- Attention spread: {report['gradcam_spread']}
- Clinical context: {report['clinical_context']}

Generate the clinical explanation:"""

    return prompt


# ══════════════════════════════════════════════
# OLLAMA API
# ══════════════════════════════════════════════

def call_ollama(prompt, model=DEFAULT_MODEL, temperature=0.3):
    """Call the local Ollama API. Returns generated text or error message."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 400,
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return "ERROR: Cannot connect to Ollama. Make sure it's running (ollama serve)."
    except requests.exceptions.Timeout:
        return "ERROR: Ollama request timed out. The model may be loading."
    except Exception as e:
        return f"ERROR: {str(e)}"


def check_ollama_available(model):
    """Check if Ollama is running and the model is available."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        models = response.json().get("models", [])
        model_names = [m["name"].split(":")[0] for m in models]

        if not models:
            print("  WARNING: No models found in Ollama. Pull one first:")
            print(f"    ollama pull {model}")
            return False

        if model not in model_names and f"{model}:latest" not in [m["name"] for m in models]:
            print(f"  WARNING: Model '{model}' not found. Available:")
            for m in models:
                print(f"    - {m['name']}")
            print(f"\n  Pull it with: ollama pull {model}")
            return False

        print(f"  ✓ Ollama running with '{model}' available")
        return True

    except requests.exceptions.ConnectionError:
        print("  ERROR: Ollama is not running. Start it with: ollama serve")
        return False


# ══════════════════════════════════════════════
# COMPOSITE VISUALIZATION CARDS
# ══════════════════════════════════════════════

def create_card(report, explanation, dataset, save_path):
    """
    Create a composite card:
    [Original + GradCAM visualization]
    [Prediction info]
    [Clinical Explanation text]
    """
    img_idx = int(report["image_id"].split("_")[1])
    pil_img, _ = dataset[img_idx]
    rgb_image = np.array(pil_img.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0

    # Load saved GradCAM visualization
    true_class_name = report["true_class"].lower().replace(" ", "_")
    is_correct = report["is_correct"]
    status = "correct" if is_correct else "wrong"
    gradcam_filename = f"img{img_idx:04d}_{status}.png"
    gradcam_path = os.path.join(GRADCAM_DIR, true_class_name, gradcam_filename)

    # Create the card
    fig = plt.figure(figsize=(14, 10))

    if os.path.exists(gradcam_path):
        saved_viz = plt.imread(gradcam_path)
        ax_top = fig.add_axes([0.02, 0.45, 0.96, 0.50])
        ax_top.imshow(saved_viz)
        ax_top.axis("off")
    else:
        ax_img = fig.add_axes([0.05, 0.50, 0.40, 0.45])
        ax_img.imshow(rgb_image)
        ax_img.set_title("Original Image", fontsize=12)
        ax_img.axis("off")

    # Prediction info bar
    pred_color = "green" if is_correct else "red"
    status_text = "CORRECT" if is_correct else "MISCLASSIFIED"
    info_text = (
        f"Predicted: {report['predicted_class']} ({report['confidence']:.1%})  |  "
        f"True: {report['true_class']}  |  [{status_text}]"
    )

    ax_info = fig.add_axes([0.02, 0.40, 0.96, 0.05])
    ax_info.text(0.5, 0.5, info_text, ha="center", va="center",
                 fontsize=12, fontweight="bold", color=pred_color,
                 transform=ax_info.transAxes)
    ax_info.axis("off")

    # Clinical explanation text
    ax_text = fig.add_axes([0.05, 0.02, 0.90, 0.36])
    ax_text.axis("off")

    wrapped = "\n".join(wrap(explanation, width=90))
    ax_text.text(0.0, 1.0, "CLINICAL EXPLANATION:", fontsize=11, fontweight="bold",
                 va="top", transform=ax_text.transAxes)
    ax_text.text(0.0, 0.90, wrapped, fontsize=10, va="top",
                 transform=ax_text.transAxes, family="serif", linespacing=1.4)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Visual Explanation → Words")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--skip-cards", action="store_true", help="Skip card generation")
    args = parser.parse_args()

    print("=" * 60)
    print("STAGE 3: VISUAL EXPLANATION → WORDS")
    print("=" * 60)
    print(f"  Model: {args.model}\n")

    # Check Ollama
    if not check_ollama_available(args.model):
        sys.exit(1)

    # Load reports from Stage 2
    reports_path = os.path.join(REPORTS_DIR, "image_reports.json")
    if not os.path.exists(reports_path):
        print(f"  ERROR: {reports_path} not found. Run stage2_gradcam.py first.")
        sys.exit(1)

    with open(reports_path, "r") as f:
        reports = json.load(f)
    print(f"  Loaded {len(reports)} structured reports\n")

    # Generate explanations
    os.makedirs(EXPLANATIONS_DIR, exist_ok=True)
    os.makedirs(CARDS_DIR, exist_ok=True)

    explanations = []
    total_time = 0

    print("[1/2] Generating clinical explanations...")
    print("-" * 60)

    for i, report in enumerate(reports):
        prompt = build_explanation_prompt(report)

        start = time.time()
        explanation = call_ollama(prompt, model=args.model)
        elapsed = time.time() - start
        total_time += elapsed

        if explanation.startswith("ERROR:"):
            print(f"\n  {explanation}")
            print("  Stopping. Fix the issue and re-run.")
            break

        result = {
            "image_id": report["image_id"],
            "true_class": report["true_class"],
            "predicted_class": report["predicted_class"],
            "confidence": report["confidence"],
            "is_correct": report["is_correct"],
            "prompt": prompt,
            "explanation": explanation,
            "model_used": args.model,
            "generation_time_seconds": round(elapsed, 1),
        }
        explanations.append(result)

        status = "✓" if report["is_correct"] else "✗"
        print(f"  [{i+1:>2}/{len(reports)}] {status} {report['image_id']} | "
              f"{report['predicted_class']} ({report['confidence']:.0%}) | "
              f"{elapsed:.1f}s")

    # Save explanations
    explanations_path = os.path.join(EXPLANATIONS_DIR, "explanations.json")
    with open(explanations_path, "w") as f:
        json.dump(explanations, f, indent=2)
    print(f"\n  Saved {len(explanations)} explanations → {explanations_path}")
    if explanations:
        print(f"  Total time: {total_time:.0f}s ({total_time/len(explanations):.1f}s avg)")

    # Create composite cards
    if not args.skip_cards and explanations:
        print("\n[2/2] Creating composite visualization cards...")
        os.makedirs(DATA_DIR, exist_ok=True)
        dataset = DermaMNIST(split="test", download=True, root=DATA_DIR, size=IMAGE_SIZE)

        for i, exp in enumerate(explanations):
            report = reports[i]
            card_filename = f"{exp['image_id']}_{('correct' if exp['is_correct'] else 'wrong')}.png"
            card_path = os.path.join(CARDS_DIR, card_filename)

            try:
                create_card(report, exp["explanation"], dataset, card_path)
                print(f"  [{i+1:>2}/{len(explanations)}] Saved → {card_filename}")
            except Exception as e:
                print(f"  [{i+1:>2}/{len(explanations)}] Card failed: {e}")

    # Print sample
    if explanations:
        print(f"\n{'=' * 60}")
        print("SAMPLE EXPLANATION:")
        print("=" * 60)
        sample = next((e for e in explanations if not e["is_correct"]), explanations[0])
        print(f"\n  Image: {sample['image_id']}")
        print(f"  Predicted: {sample['predicted_class']} ({sample['confidence']:.1%})")
        print(f"  True: {sample['true_class']}")
        print(f"  Status: {'Correct' if sample['is_correct'] else 'MISCLASSIFIED'}")
        print(f"\n  {sample['explanation'][:300]}...")

    print(f"\n{'=' * 60}")
    print(f"✓ Stage 3 complete. Full pipeline finished.")
    print(f"  Explanations: outputs/explanations/explanations.json")
    print(f"  Cards: outputs/explanations/cards/")
